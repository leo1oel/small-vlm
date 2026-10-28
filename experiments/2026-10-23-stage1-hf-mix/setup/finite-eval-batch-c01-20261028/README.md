# Fixed remaining evaluation batch C01

New, one-shot continuation authorized by the owner on 2026-10-28, with firstmate comments 6468321756 / 6468322191. This list contains exactly 33 remaining one-GPU checkpoint jobs and six unsubmitted three-pass CPU judges. Completed training, final scores, captions and the two completed judges are excluded.

PR80 N/1000 and PR82 S/1000 are canaries: the other 31 GPU jobs require both passed completion and verified output gates. Capacity remains eight GPU jobs across both experiments, including queued/unknown submissions, and two CPU judges. A public worker completion or native terminal state retires polling; worker-terminal capacity accounting does not assert verified native allocation release.

The local driver serves only this immutable list, with a 48-hour bound and a one-shot invocation marker. It checks current PR heads, comments, reviews, review comments and approval before each dispatch. Failure, unknown submission, changed PR state or STOP halts new dispatch. It never restarts jobs, discovers work, modifies scientific settings or creates recurring automation. All raw scheduler responses and private subprocess logs remain unread. The previous B02 process and all consumed submitters must never be replayed.
