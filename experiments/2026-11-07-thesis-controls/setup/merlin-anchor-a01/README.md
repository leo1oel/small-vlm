# SMA-66 initial anchor package

Approved head9acf895e. This package permits only the two prescribed4-step anchors: P loss12.357720375061035 and R-SEP loss3.469667911529541 at relative tolerance1e-4, seed42,world4,GA2,8000tokens,full22667step horizon/default throughput. No extra training or formal submission is permitted by its contract. The three new-arm full smokes and judges follow both passed anchors in fresh controls.

The diagnosed outer observation semantics from SMA65 are preserved: Trainer microbatch-mean loss and token-pooled diagnostic CE have distinct aggregation; original objective flags, absence of single CE/KL and exact step1 tolerances are still checked. No scientific code is patched. All nonfinite values stop immediately. Future formals retain the registered postwarmup gradient guard.

Verified shared corpus is read without GPU copying. Runtime/model input preparation is local, serialized, fullSHA and strict-identity checked, at most8source streams. The runtime limit correction is the tested unsubmitted SMA65a07 version. No scheduler controller or retry loop. Public phases/numeric receipts only; private child logs are not read.
