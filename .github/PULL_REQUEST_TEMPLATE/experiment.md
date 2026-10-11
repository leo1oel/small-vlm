<!-- markdownlint-disable-file MD041 -- PR bodies take their title from the PR, not an H1 -->

<!--
Experiment PR. Lifecycle and rules: docs/experiment-workflow.md. Keep this body in sync with the spec.
Labels: `experiment` plus the current stage (exp:proposed, exp:approved, exp:running, exp:results).
-->

## Summary

**Experiment:** [`<id>`](https://github.com/leo1oel/small-vlm/blob/exp/%3Cid%3E/experiments/%3Cid%3E/README.md): \<the question, one sentence>

\<one small diagram or table of the arms and exactly what differs between them>

**Run:** `<launcher and args>` at `<commit, filled at approval>`, budget \<jobs x GPUs x hours>, outputs under `<output_root>`.

## Evidence

- **Before:** \<smoke job id and the log lines that show the launch works: loss at the first steps, resume check, composed overrides>
    **After:** \<filled at the results stage: the answer to the question and the headline table, linked to the spec's Results>

## Merge Danger

**Door:** \<two-way for a record plus default-off code; one-way if it changes defaults other experiments inherit>

**Blast Radius:** \<one word, e.g. none, configs, trainer>

\<what changes for other runs if this merges: shared configs, launchers, default flags>

## Review

- [ ] Proposed: approve the run by adding `exp:approved` or commenting "approved"; any code change after approval needs a new approval.
- [ ] Results: the Results section answers the question and is ready to merge.
