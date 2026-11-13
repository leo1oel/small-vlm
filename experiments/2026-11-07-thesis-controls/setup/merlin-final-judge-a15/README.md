# SMA-66 final CAPEval: one pass per owner decision

Prepared for future final evaluations only. Owner/firstmate comment 6759855593 on PR102 (2026-11-10) changes only CAPEval judging to one pass per arm. All captions, 300-image scope, training code/settings, seed and arms remain unchanged. P+SEP and P-none use two-pass captions; R-JOINT uses single-pass captions. Reused comparator judgments are excluded.

This fresh a15 operational package supersedes the never-submitted three-pass a09 package. One CPU job, 4 CPUs, 32GB, 12-hour outer timeout. The approved evaluator and eight API workers are unchanged. Complete per-image verdicts, zero errors, finite metrics and exactly one pass in the summary are required. Existing judge directories fail closed. Local SHA-verified input staging and global NAS preparation budget remain enforced. No job is submitted by this preparation.
