#!/usr/bin/env bash
# Create or update the GitHub labels of the experiment PR lifecycle
# (docs/experiment-workflow.md). Idempotent; run once per repository with gh authenticated.
set -euo pipefail
gh label create experiment --force --color 5319e7 --description "Experiment PR with a spec under experiments/"
gh label create exp:proposed --force --color c5def5 --description "Spec ready for review; not run yet"
gh label create exp:approved --force --color 0e8a16 --description "Captain approved running the recorded commit"
gh label create exp:running --force --color fbca04 --description "Jobs submitted; see the spec's jobs"
gh label create exp:results --force --color 1d76db --description "Runs finished; results ready for review"
