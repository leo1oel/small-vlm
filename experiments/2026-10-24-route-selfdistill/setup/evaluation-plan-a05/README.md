# SMA-58 evaluation preparation

This is a fixed inventory of the approved evaluation and checkpoint-return work, not a submitted job or scheduler. All four formal runs must produce successful training evidence and complete checkpoints before their dependent work starts. The 29 GPU units cover four final score/caption pairs, sixteen milestone suites and five additional self-distillation two-pass COCO1000 scores. Four CPU judge jobs run three passes each.

Use the exact approved launchers and full datasets, with the original MATH/greedy/2048-token protocol and milestone geometry limit. Bind every checkpoint and shared-input identity before submission. A successful summary file alone is insufficient: the original summarizer permits missing measurements, so all required coverage must be verified separately. Preserve original outputs and only recover missing judge rows after a diagnosed error.

Return all twenty required Stage-2 checkpoints without optimizer state. Report paired 10,000-draw intervals and the predetermined decision rules; scientific acceptance and any further experiments wait for the captain.
