# Evaluation termination and retained outputs

At 2026-10-27 06:27:50 UTC (14:27 SGT), all four jobs were recorded by the native platform as status 7 / killed. The platform explicitly attributes termination to three-hour mean SM utilization below 20%. The exact kill timestamps were not returned. The native observation is kept separate from worker receipts: only PR80 n-dist-mix emitted a failed completion (06:11:09 UTC, exit 2, SystemExit, captions); seven jobs across the two PRs have no terminal worker receipt. Missing worker receipts do not override established native termination.

At 06:31 UTC, all four final score units were rechecked against every file size and SHA in their successful verification receipts. Checkpoint file identities still match the launch configuration. 619/1200 CAPEval captions survived. Every retained key belongs to the original 300-image checklist, all values are nonempty, and provenance matches the exact original checkpoint and max-new-tokens 2048 / no intervention settings. The compressed snapshots decode to the exact SHA-verified public bytes. These are incomplete caption results, not complete CAPEval or scientific acceptance.

| Arm | Terminal job | Retained captions |
| --- | --- | --- |
| n-dist | `a940c39012312362` | 172/300 |
| n-dist-mix | `afc4320973e58dd9` | 170/300 |
| x-dist | `93ed83bc1ec96802` | 109/300 |
| x-dist-mix | `c73536a48f9e602a` | 168/300 |

## Recovery conditions

- All original jobs are retired from native polling and the active job list is empty. Original submit/config invocations remain consumed. No stop, relaunch, allocation or frozen-source change was performed in this update.
- Keep the completed score artifacts and their receipts. A fresh recovery adapter must validate and skip these units; replaying the original full worker would reject existing outputs or redo completed work.
- Caption recovery can fill only missing image keys with the original frozen evaluator after matching checkpoint identity, provenance, checklist, MATH backend and decoding. Preserve the terminal snapshot first. No unknown or empty entries may be accepted, and the final full coverage/metadata checks still apply.
- Four milestone units per arm remain unstarted. PR82 self-distillation also has five pending two-pass COCO units. The original three CPU judge passes, statistical comparison and checkpoint returns remain pending.
- An efficient execution/placement plan remains unresolved. A same-shape eight-job relaunch would not address the measured low utilization. Independent useful evaluation work could be packed subject to memory and output-equivalence validation; core evaluator batching/pipeline changes would require review of a new head. Neither approach is implemented or claimed to meet the threshold. No artificial load or watchdog evasion is allowed.

Scientific training remains complete and its approved code, checkpoints, arms, seed and evaluation protocol are unchanged. This is an operational evaluation failure; no scientific outcome is inferred.
