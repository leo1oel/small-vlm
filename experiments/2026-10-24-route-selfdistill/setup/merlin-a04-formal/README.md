# PR82 formal training a04

Four one-shot formal submissions after a03 smoke passed: n-dist, x-dist, x-route and n-selfdistill. Each gets exactly 4 H100, 32 CPUs, 512,000 MiB, seed 42, 22,667 steps, original 4 x GA2 x 8,000 tokens, LR 2e-5 and fp32-master/bf16 recipe at 0c06930c2717cca10d9494822fbb57f97b1bcb8c. The worker is byte-identical to the validated a03 worker, whose existing train branch enforces full-run parameters through the approved launcher.

Each config pins passed smoke completion and smoke gate SHA, passed CPU shared publication, and original manifest. All four jobs read the persistent verified shared inputs directly; no corpus copies. The 16-hour outer limit covers bounded preparation and up to 12 hours of actual training. Fresh per-arm control/output paths and consumed submission receipts prevent replay. Unknown submission outcomes require reconciliation before any further action.

The attached independent smoke verification covers both four-step/world4 traces, finite loss and gradients, memory below 80 GiB, all routing/self-distillation conditions and all three exact-path/math COCO20 outputs. Technical smoke acceptance is not scientific acceptance. Final and milestone Tier-A evaluation, additional two-pass COCO1000 for S, checkpoint return and scientific closeout remain required. No recurring automation is installed.
