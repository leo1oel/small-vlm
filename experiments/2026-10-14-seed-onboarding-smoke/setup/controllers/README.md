# Explicit native controllers for Smoke 1 a02

These scripts are prepared and copied, with matching SHA256, to `/tmp/` on the
submission host (`ssh 63662`). **None has been executed.** They submit no job or
publish no training continuation unless actual required evidence is complete.
Each submission is create-only; after an uncertain outcome inspect the native
platform and receipt before any retry. No polling, alarm suppression, secret
loading or artificial GPU work is performed by these controllers.

Order, only after the stated actual prerequisite:

1. Passed a02 four-step completion: run `python3 /tmp/small-vlm-submit-four-image-eval-a02.py`.
1. Passed four-image evaluation: run `python3 /tmp/small-vlm-submit-four-image-judge-a02.py`.
1. Passed four-image judge, allocation still alive, all source/result hashes matching:
    run `python3 /tmp/small-vlm-release-smoke1-a02.py --approval-sha256 8bda234146ec0f769198e738cd29bffc9a89c26cb5d1da6250f8b6b099a4971a`.
1. Passed a02 300-step completion: run `python3 /tmp/small-vlm-submit-full-eval-a02.py`.
1. Passed full100-image evaluation: run `python3 /tmp/small-vlm-submit-full-judge-a02.py`.

The first three bind the immutable source HEAD
`1bc1637e464ea0a835fafa54a9d5ed2c86790cf8`, recorded commit `1453f6177b06bf697fd069a79de1601b376ca907`,
and actual allocation `4d8253a5de242374`. Full100 eval/judge bind separate clean
checkouts at `f369599560589a6045992e237389f693df5365d2`, prepared at 15:21–15:22 UTC.
All retain approved scientific core `54d535b3f5d681fca4a3f1bf1d1cf635cd5a42b1`.
Original frozen files remain untouched. The release controller replays the frozen
full-worker gate in memory, validates every input before writing, and publishes
the continuation last. An absent/failed prerequisite is not permission to relax
its checks. Review actual results before running the appropriate controller.

The sole approval evidence is the live audit at
`$VLM_SCRATCH/setup/smoke1-local-allocation-a02/approval-sync-audit.json`, SHA256
`8bda234146ec0f769198e738cd29bffc9a89c26cb5d1da6250f8b6b099a4971a`.
It verifies the captain's original PR approval, frozen spec, allowed source diff,
and a current successful `sync --no-linear --no-wandb` with no lifecycle change.
It explicitly distinguishes this current audit from the original manually
recorded a02 head in the Log; no missing historical stdout is invented.

| Controller                                 | SHA256                                                             |
| ------------------------------------------ | ------------------------------------------------------------------ |
| `small-vlm-submit-four-image-eval-a02.py`  | `f40435dbf3a671c80ba0d4bdb04ac936338d4bff350b2898298fe770120d8934` |
| `small-vlm-submit-four-image-judge-a02.py` | `1a060ccea3bd6f20f5901c0cfa046bf623fac3236798e1dba4838bcc0ccb57ea` |
| `small-vlm-release-smoke1-a02.py`          | `156e2ee2696739d47c2dcd05a6f708c4b2246a8c42534bbe4f67719ae23a7200` |
| `small-vlm-submit-full-eval-a02.py`        | `774f956dc5dd91f7e01a7b6a4b5b4c83e98e20de185a8102310c560255d43e49` |
| `small-vlm-submit-full-judge-a02.py`       | `415358c65b552ea63d240a34f47ee32f4076894a46d843c43f8e0456c3f66150` |
