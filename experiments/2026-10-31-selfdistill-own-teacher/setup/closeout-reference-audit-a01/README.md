# Observation-only reference-path recovery

The approved PR89 executable tree predates the SMA-58 results directory. Its
native evaluation command still computes the prescribed measurements, but the
post-command output validator cannot open the reference in that checkout.
PR93 and PR94 contain the same committed reference bytes (SHA256
`d61ff5def3a7e50a177e5068d31e39b68e9feec426ad05e1f89dfacfa06e848c`).

After an actual terminal `FileNotFoundError` specifically in `score_gate`, with
science-command exit 0, this read-only audit of the outputs uses the reference
from the clean PR94 executable tree. It reruns every original output gate and
writes a separate labelled receipt. The original failed completion is retained.
It does not rerun scores, change training or scientific code, read private logs,
load a checkpoint or submit a job. Each audit output is exclusive/one-shot.
Other failures are refused. Owner authorization covers observation-only recovery.
