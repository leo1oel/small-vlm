# SMA-66 prescribed smoke judges

Prepared sources only. No configs or native jobs. Previous packages and consumed submissions are preserved.

Approved head 9acf895ea5568ef2976b2d59b98e28cb93f0d538. Exactly the three new arms: n-twopass-rsep and n-none-twopass use two_pass; n-reader-joint uses single. One CPU judge pass over the 20 smoke images after its complete four-step training and scoring gates.

No GPU request. Runtime and input staging share the original worker-local lock and an eight-reader total bound. All bytes and SHA are verified, strict identity is required for cache reuse. Output error receipts contain only exception classes and frame coordinates; no private log is read.
