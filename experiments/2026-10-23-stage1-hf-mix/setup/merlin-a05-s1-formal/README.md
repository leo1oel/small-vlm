# PR80 formal Stage-1 a05

Prepared continuation for the approved Stage-1: 4 H100 / 32 CPUs / 512,000 MiB, 12,520 steps, global 1,024 images (4 x 128 x GA2), seed42, original mixture, exclusions, LR/schedule and fp32-master/bf16 compute at ca9812f3ee6eee3ea9064af6a94aa1f26fdf62ce. The worker is byte-identical to a04; its existing full branch additionally checks the passed smoke receipt and gate. It freshly resolves HF_TOKEN from 1Password in memory at job start.

Only templates exist until the smoke passes. A fresh configuration will then bind the exact smoke completion and gate SHA, with the original benchmark gate and all source hashes. No training can submit with a template. The one-shot submitter refuses failed, incomplete, changed or mismatched smoke evidence and existing formal output; unknown scheduler outcomes require reconciliation. The 16-hour outer limit covers bounded input/runtime staging plus up to 12 hours training. No timer or automatic retry is installed.
