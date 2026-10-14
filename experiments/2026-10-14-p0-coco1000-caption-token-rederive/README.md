---
id: 2026-10-14-p0-coco1000-caption-token-rederive
title: "[P0] P0.1 Re-derive the COCO-1000 claims on caption tokens"
# proposed -> approved -> running -> results -> done, or abandoned (docs/experiment-workflow.md)
status: proposed
owner: firstmate (svlm-campaign-linear)
# The agent that launches it once approved. The runner:<name> label on the Linear issue wins over this field; empty means tillicum, the captain's own agent (docs/experiment-workflow.md#runners).
runner: tillicum
question: Do the draft's COCO-1000 comparisons (Table 2/3 replacements, precision controls, direct pair) keep their sign when the NLL is computed on caption tokens only?
pr: # full https:// URL once the PR is open
# Linear issue (e.g. SMA-12) where the captain discusses and approves; `new --from-linear`, `new --create-linear` or `link` fills it.
linear: SMA-11
# Becomes exp/sma-12-YYYY-MM-DD-slug when linked, so Linear's GitHub integration links the PR.
branch: exp/sma-11-2026-10-14-p0-coco1000-caption-token-rederive
# Full SHA the jobs run, recorded at approval. Later commits may only touch experiments/.
commit:
config: none (rescoring of existing COCO-1000 outputs)
launcher: devtools/paper_heldout_score.py caption-token fields; summary script TBD-in-code
# The cluster profile the jobs run on (docs/clusters/<name>.md); required once launched.
cluster:
# Absolute path on the runner's cluster, normally $VLM_RUNS_ROOT/<id>.
output_root: $VLM_RUNS_ROOT/2026-10-14-p0-coco1000-caption-token-rederive
gpu_budget: 0 GPU-h if every per-sample decomposition exists; else 1 MIG job of about 1 h per missing checkpoint
# The Slurm jobs (or, off Slurm, launch ids) whose completion finishes the run; move superseded jobs to the Log.
jobs: []
#  - {id: 123456, arm: baseline, kind: train}
result: # one line, filled at the results stage
# Checkpoints the runner uploads to Azure for later analysis (devtools/checkpoint_return.py): always the final one of every run, plus these steps; optimizer: true adds optimizer and resume state.
return_checkpoints: {steps: [], optimizer: false}
# W&B (project small-vlm, group = id; runs are named <id>/<arm>): `experiments.py wandb <id>` and `sync` fill runs with each arm's run URL; report is an optional W&B report URL.
wandb:
  runs: {}
  report:
---

# [P0] P0.1 Re-derive the COCO-1000 claims on caption tokens

**Phase 0, approved in the design report's section 14 (decision 1).**
Analysis only: no training, existing checkpoints, MIG slices and judge API calls.
Runs on Tillicum (runner `tillicum`), short `--qos=debug` jobs on `gpu-h200-mig`.
Mostly CPU: it rescores the per-sample decompositions already on disk.
Design report: `/gpfs/projects/krishna/jiaweigu/firstmate/data/svlm-paper-exp-design/report.md` (sections cited below); summary: <https://linear.app/leonardo6/document/how-native-are-native-vlms-training-campaign-design-summary-a1125cf6377d>.

## Question and hypothesis

COCO-1000 NLL as published counts the EOS target, which is 18-23% of the tokens after short references (bug B4); on caption tokens the gated-vs-external shuffle gap flips (+0.040 to -0.142), the conditional-vs-control blank gap flips, and the fp32-vs-bf16 correct-NLL ranking flips.
The captain chose caption-token NLL as the primary COCO-1000 metric (section 14, decision 3; open call SMA-3), so every COCO-1000 number the paper cites is re-derived here before any new run is compared with it.
Builds on `svlm-deep-audit-3` section 3.2 and the caption-token fields added in `svlm-audit-3-fixes`.

## Design

### Units

| Unit                       | Checkpoints                                                                         | What is computed                                                                                                        | Cost                                                     |
| -------------------------- | ----------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------- |
| fp32 references            | the six checkpoints below                                                           | caption-token NLL on correct / shuffled / blank images, shuffle and blank gaps, paired CIs; with-EOS values beside them | CPU, or 1 MIG-h per checkpoint lacking per-sample output |
| Table 2/3 replacement rows | the bf16-era rows of `docs/paper-supplements-20261002.md` section 2 (main checkout) | the same fields, flagged as bf16-era                                                                                    | CPU                                                      |
| Claim table                | outputs above                                                                       | for each COCO-1000 claim in the draft: sign and CI under with-EOS vs caption-token NLL                                  | CPU                                                      |

Existing fp32 reference checkpoints (Tillicum; copied to Azure by svlm-campaign-data because `/gpfs/scrubbed` purges after 60 idle days):

| Checkpoint                                     | Path                                                                                                                  |
| ---------------------------------------------- | --------------------------------------------------------------------------------------------------------------------- |
| fp32 ARM-E control (continued distillation)    | `/gpfs/scrubbed/jiawei/vision-distill-stage1/precision-controls-20261006/control/fp32/full/checkpoint-22667`          |
| fp32 ARM-E conditional reader                  | `/gpfs/scrubbed/jiawei/vision-distill-stage1/precision-controls-20261006/conditional/fp32/full/checkpoint-22667`      |
| fp32 direct native, CE                         | `/gpfs/scrubbed/jiawei/vision-distill-stage1/caption-direct-matched-fp32-20261007/ce/full/checkpoint-22667`           |
| fp32 direct native, CE + distill               | `/gpfs/scrubbed/jiawei/vision-distill-stage1/caption-direct-matched-fp32-20261007/distill/full/checkpoint-22667`      |
| external ARM-E encoder (tower fp32, LM bf16)   | `/gpfs/scrubbed/jiawei/vision-distill-stage1/caption-external-arm-e-encoder-20260830/trainable-full/checkpoint-22667` |
| external SigLIP2-so400m (storage not verified) | `/gpfs/scrubbed/jiawei/vision-distill-stage1/caption-qwen3-0.6b-siglip2-so400m-naflex-1m/checkpoint-22667`            |

### Evaluation and decision rule

| Setting        | Value                                                                                                                                                                                                              |
| -------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| Primary metric | COCO-1000 caption-token NLL and its shuffle and blank gaps                                                                                                                                                         |
| Decision rule  | a claim whose caption-token paired CI excludes zero with the opposite sign is marked reversed; one whose CI covers zero is marked unsupported; the paper cites only caption-token numbers, with-EOS in an appendix |
| Statistics     | paired image-level bootstrap, 10,000 draws, over the 1,000 pairs                                                                                                                                                   |

### Cost and placement

| Setting | Value                                                                                        |
| ------- | -------------------------------------------------------------------------------------------- |
| GPU-h   | 0 (about 1 MIG-h per checkpoint only if per-sample output is missing)                        |
| Where   | Tillicum, login node for the rescoring, `gpu-h200-mig` `--qos=debug` for any missing scoring |

### Code status

Names marked TBD-in-code are the planned names; the spec is updated to the landed names before its PR opens.

| Piece                                                     | Owner                         | Status      |
| --------------------------------------------------------- | ----------------------------- | ----------- |
| caption-token fields in `devtools/paper_heldout_score.py` | exists (`svlm-audit-3-fixes`) | main        |
| claim-table summary over existing outputs                 | svlm-campaign-eval-code       | TBD-in-code |

## Run

Environment: cluster `tillicum` ([docs/clusters/tillicum.md](../../docs/clusters/tillicum.md)), venv `small-vlm-t214` (torch 2.14.1, transformers 5.19.0), modules `gcc/13.4.0 cuda/13.0.0`, account `video`, `gpu-h200-mig` slices under `--qos=debug`.

```bash
# per checkpoint that lacks per-sample caption-token output (MIG, debug QoS)
devtools/submit.sh eval --qos=debug --time=01:00:00 --wrap \
  "uv run --no-sync python devtools/paper_heldout_score.py --checkpoint <ckpt> --output $ROOT/coco1000/<name>"
# then the summary (login node, small)
uv run --no-sync python <claim-table script, TBD-in-code> $ROOT/coco1000 > $ROOT/claims.md
```

Smoke check before approval: not run yet; it runs once the TBD-in-code pieces land.

## Expected outputs

- `<output_root>/coco1000/<name>/` per-sample fields
- `<output_root>/claims.md`: one row per draft claim

## Evaluation plan

The metrics, checkpoints, primary metric and decision rule are in the Design section's evaluation table, fixed before launch as the workflow requires.
Results use `experiments.py collect` for evaluation outputs and `checkpoint_return.py upload` for checkpoints.

## Results

Filled at the results stage.

## Log

- 2026-10-14: proposed by firstmate (svlm-campaign-linear) from the approved design report (section 14 decisions and the captain's two conditions); code pieces marked TBD-in-code are being built by svlm-campaign-train-code and svlm-campaign-eval-code.
