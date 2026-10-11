<!-- markdownlint-disable-file MD041 -- PR bodies take their title from the PR, not an H1 -->

<!--
Experiment PR. Lifecycle and rules: docs/experiment-workflow.md. Keep this body in sync with the spec.
Title: start with the Linear identifier ("SMA-12: ..."); the branch exp/sma-12-<id> links the PR to the issue.
Labels: `experiment` plus the current stage (exp:proposed, exp:approved, exp:running, exp:results).
Discussion and approval happen on the Linear issue; this PR is for the code and spec diff.
An agent on another cluster has no Linear access: it discusses here, and firstmate copies the captain's Linear approval onto this PR as exp:approved.
-->

## Summary

**Experiment:** [`<id>`](https://github.com/leo1oel/small-vlm/blob/%3Cbranch%3E/experiments/%3Cid%3E/README.md): \<the question, one sentence>

**Linear:** [SMA-\<n>](https://linear.app/leonardo6/issue/SMA-%3Cn%3E), where the captain discusses and approves the run.

\<one small diagram or table of the arms and exactly what differs between them>

**Run:** `<launcher and args>` at `<commit, filled at approval>` by runner `<runner>` on cluster `<cluster>`, budget \<jobs x GPUs x hours>, outputs under `<output_root>`.

## Evidence

- **Before:** \<smoke job id and the log lines that show the launch works: loss at the first steps, resume check, composed overrides>
    **After:** \<filled at the results stage: the answer to the question and the headline table, linked to the spec's Results>

## Merge Danger

**Door:** \<two-way for a record plus default-off code; one-way if it changes defaults other experiments inherit>

**Blast Radius:** \<one word, e.g. none, configs, trainer>

\<what changes for other runs if this merges: shared configs, launchers, default flags>

## Review

- [ ] Proposed: approve the run by moving the Linear issue to Approved (or adding `exp:approved` here); any code change after approval needs a new approval.
- [ ] Results: the Results section answers the question and is ready to merge; merging moves the issue to Done.
