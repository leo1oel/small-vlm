# Missing-input CPU judge recovery

The original CPU judge children exited before producing any result files. Public
manifest inspection establishes that their image-only local cache omitted the
official CAPEval Python modules and gt_caption.jsonl. Private exceptions were not
read. This fresh attempt is bound to the original terminal completion SHA and
rejects any original partial judge output. It does not repeat caption inference.

This package stages only the complete official CAPEval input (347 files,
125181180 bytes; official commit 4097b9c8f246609b426f14791caf9f74e7e44657)
into a worker-local manifest-addressed cache under the existing staging lock.
All files are SHA-verified before atomic publication; cache reuse checks strict
file identity. The forty-five source files were also verified against git.
It imports the exact official modules and verifies ground truth before resolving
secrets in memory or starting API requests. No credential value enters receipts.

The approved scientific judge is unchanged: same captions, 300 images / 14965
items, three independent passes, eight API workers, default 8192 completion
tokens and five output retries. Each pass must have zero errors and full verdict
coverage. The wrapper adds public stage and exception-type/frame receipts only.
No model, seed, setting, tolerance, arm or dataset identity changes. No GPU, model
cache or training-corpus copy is used. Frozen scientific checkout stays clean.
Original failure receipts and outputs remain intact. Every submission is one-shot.
