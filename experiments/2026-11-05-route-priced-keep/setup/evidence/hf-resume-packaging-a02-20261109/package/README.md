# Four-reader lossless recovery packaging

Fresh successor of deployed, never-submitted resume-a01. Exactly the original 715 recovery files / 417236919014 bytes for 65 historical checkpoints. No new SMA65 or SMA66 artifacts, no FreeMorph target, no training.

Eight allocated CPU cores, zero GPUs, four total concurrent NAS read streams across source compression and persistent archive verification. gzip-6 and deterministic metadata, complete source SHA, decompression/restore byte+SHA, persistent archive SHA, strict identity and retained partials are unchanged. Worker-local disk and at least source bytes x1.02 +100 GB free are required. Fresh local/control/persistent output directories; the unused a01 package is preserved.

Submission is one-shot and requires completed 65-checkpoint model delivery and the current public-receipt preparation budget gate. Four CPU packaging readers may overlap one eight-reader GPU preparation, total at most twelve, never a third pool. Packaging performs no HF writes; actual compressed size, fresh quota and the complete restore audit gate the later dedicated small-vlm resume upload.
