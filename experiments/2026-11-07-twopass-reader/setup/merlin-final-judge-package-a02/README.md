# SMA-65 final P and P+R judges

Prepared sources only. No configs or native jobs. Previous packages and consumed submissions are preserved.

Approved head 16c9545e2cf2d8aaddb06c108df1efe47bf97608. Only n-twopass and n-twopass-sep final two-pass evaluations, three judge passes over 300 images. Already accepted S-own judging is excluded.

No GPU request. Runtime and input staging share the original worker-local lock and an eight-reader total bound. All bytes and SHA are verified, strict identity is required for cache reuse. Output error receipts contain only exception classes and frame coordinates; no private log is read.
