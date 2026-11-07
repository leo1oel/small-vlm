---
id: 2026-11-06-twopass-benchmarks
title: Benchmark the self-distilled native two-pass path (S, S-own) against X-dist at 0.6B
# proposed -> approved -> running -> results -> done, or abandoned (docs/experiment-workflow.md)
status: results
owner: firstmate (svlm-twopass-bench)
# The agent that launches it once approved. The runner:<name> label on the Linear issue wins over this field; empty means tillicum, the captain's own agent (docs/experiment-workflow.md#runners).
runner: tillicum
question: On the 0.6B campaign recipe, on which tier-A benchmarks does the two-pass path of the self-distilled native models (SMA-58 S, SMA-59 S-own) match or beat X-dist, and how much does it gain over the same checkpoints' single pass at X-dist's inference compute?
pr: https://github.com/leo1oel/small-vlm/pull/99
# Linear issue (e.g. SMA-12) where the captain discusses and approves; `new --from-linear`, `new --create-linear` or `link` fills it.
linear: SMA-64
# Becomes exp/sma-12-2026-11-06-twopass-benchmarks when linked, so Linear's GitHub integration links the PR.
branch: exp/sma-64-2026-11-06-twopass-benchmarks
# Full SHA the jobs run, recorded at approval. Later commits may only touch experiments/.
commit: a2b62c359a1b39b255307bf923b2731c4efc783b
config: none (evaluation only; the final checkpoints of SMA-58 n-selfdistill-s42 and SMA-59 n-selfdistill-own-s42)
launcher: devtools/two_pass_harness_check.py (anchor), SELF_DISTILL_PATH=two_pass devtools/eval_tier_a.sh per two-pass arm, devtools/eval_tier_a.sh per comparator, devtools/inference_cost.py, then experiments/2026-11-06-twopass-benchmarks/compare.sh
# The cluster profile the jobs run on (docs/clusters/<name>.md); required once launched.
cluster: tillicum
# Absolute path on the runner's cluster, normally $VLM_RUNS_ROOT/<id>.
output_root: /gpfs/scrubbed/jiawei/svlm-twopass-bench/run
gpu_budget: no training; about 14 H200 MIG-slice hours (1g.18gb, about 2 full-H200 hours at 1/7 the rate each) for two two-pass and four single-path tier-A evaluations, the anchor and the cost job, plus 18 CAPEval judge passes as CPU jobs
# The Slurm jobs (or, off Slurm, launch ids) whose completion finishes the run; move superseded jobs to the Log.
jobs:
  - {id: 425294, arm: anchor, kind: eval}
  - {id: 425269, arm: n-selfdistill-s42-twopass, kind: formal, part: eval-scores}
  - {id: 425270, arm: n-selfdistill-s42-twopass, kind: formal, part: eval-captions}
  - {id: 425271, arm: n-selfdistill-s42-twopass, kind: judge, part: judge}
  - {id: 425272, arm: n-selfdistill-s42-twopass, kind: eval, part: eval-summary}
  - {id: 425273, arm: n-selfdistill-own-s42-twopass, kind: formal, part: eval-scores}
  - {id: 425274, arm: n-selfdistill-own-s42-twopass, kind: formal, part: eval-captions}
  - {id: 425275, arm: n-selfdistill-own-s42-twopass, kind: judge, part: judge}
  - {id: 425276, arm: n-selfdistill-own-s42-twopass, kind: eval, part: eval-summary}
  - {id: 425277, arm: n-dist-s42, kind: formal, part: eval-scores}
  - {id: 425278, arm: n-dist-s42, kind: formal, part: eval-captions}
  - {id: 425279, arm: n-dist-s42, kind: judge, part: judge}
  - {id: 425280, arm: n-dist-s42, kind: eval, part: eval-summary}
  - {id: 425281, arm: x-dist-s42, kind: formal, part: eval-scores}
  - {id: 425282, arm: x-dist-s42, kind: formal, part: eval-captions}
  - {id: 425283, arm: x-dist-s42, kind: judge, part: judge}
  - {id: 425284, arm: x-dist-s42, kind: eval, part: eval-summary}
  - {id: 425285, arm: n-selfdistill-s42, kind: formal, part: eval-scores}
  - {id: 425286, arm: n-selfdistill-s42, kind: formal, part: eval-captions}
  - {id: 425287, arm: n-selfdistill-s42, kind: judge, part: judge}
  - {id: 425288, arm: n-selfdistill-s42, kind: eval, part: eval-summary}
  - {id: 425289, arm: n-selfdistill-own-s42, kind: formal, part: eval-scores}
  - {id: 425290, arm: n-selfdistill-own-s42, kind: formal, part: eval-captions}
  - {id: 425291, arm: n-selfdistill-own-s42, kind: judge, part: judge}
  - {id: 425292, arm: n-selfdistill-own-s42, kind: eval, part: eval-summary}
  - {id: 425293, arm: cost, kind: eval}
#  - {id: 123456, arm: baseline, kind: train}
result: "At matched parameters and compute, two-pass matches X-dist on SugarCrepe and image-only POPE, beats it on referenced POPE, trails it on COCO (+0.09 nats, 69% of G closed), ReCap and ImageNet-100, and sits 2.2-3.5 pp behind on CAPEval; it beats its own single pass on COCO, ReCap, SugarCrepe and CAPEval P."
# The TL;DR `sync` keeps at the top of the Linear issue, in plain words a researcher reads in 15 seconds: numbers with their interval, no job ids or internal arm names (docs/experiment-workflow.md#the-tldr).
# question defaults to the question above; fill answer and meaning with the results; needs_decision names the decision the captain must make (sync labels the issue needs-decision while it is set) and is emptied once decided.
# progress and eta extend the Status line while it runs (sync counts Slurm jobs itself); setup is the key configuration at a glance, one row per setting.
tldr:
  question: The self-distilled native models' two-pass path (encode the image with the model's own single pass, then read those image rows again as plain tokens with the same weights) closes 69% of the native-to-tower caption gap; does it also match the separate-tower model on the benchmarks, at the same inference compute and parameter count?
  answer: "Partly. At the same parameters and compute as the tower, the two-pass path ties it on compositional matching (SugarCrepe -0.002 [-0.007, +0.004]) and on POPE, closes 69% of the caption-NLL gap and about half of the CAPEval gap (C -2.4 pp, CI touching zero), and stays behind on zero-shot ImageNet-100 (-0.05)."
  meaning: "Most of what the tower adds is the schedule (encode first, read after), not extra parameters: the same weights get most of the way when run twice. The rest, mainly CAPEval precision and ImageNet zero-shot, comes from training one set of weights for both passes."
  needs_decision:
  progress: "all 26 jobs done (anchor, six tier-A evaluations, 18 judge passes, cost)"
  eta:
  setup:
    Checkpoints: final checkpoints (22,667 steps, seed 42) of the two self-distilled native models, shared-weight teacher (SMA-58) and own-norm and connector teacher (SMA-59), each evaluated on its two-pass path; no training
    Comparators: the same checkpoints' single passes, the native baseline and the separate-tower baseline, re-evaluated on the same cluster and code (their merlin results serve as a reproduction check)
    Benchmarks: the full tier-A set, COCO-1000 and ReCap-256 with shuffled and blank gaps, CAPEval C and P (three judge passes), POPE, SugarCrepe and zero-shot ImageNet-100
    Cost readout: parameters, image-token FLOPs and measured prefill and decode times per image for single pass, two-pass and tower, on one GPU in one job
    Seeds: 42 only (one checkpoint per arm, no extra seeds)
    Compute: Tillicum, H200 MIG slices, about 14 slice-hours (about 2 full-GPU hours) plus 18 judge passes on CPU
# Checkpoints the runner uploads to Azure for later analysis (devtools/checkpoint_return.py): always the final one of every run, plus these steps; optimizer: true adds optimizer and resume state.
return_checkpoints: {steps: [], optimizer: false}
# W&B (project small-vlm, group = id; runs are named <id>/<arm>): `experiments.py wandb <id>` and `sync` fill runs with each arm's run URL; report is an optional W&B report URL.
wandb:
  runs: {}
  report:
---

# Benchmark the self-distilled native two-pass path (S, S-own) against X-dist at 0.6B

Evaluation only: no training, one seed, the two final checkpoints SMA-58 and SMA-59 already returned to Azure.
Runs on Tillicum (runner `tillicum`, firstmate) on MIG slices, as the owner asked ("这个评估你自己提交 tillicum 就可以吧"); the checkpoints were trained on merlin and come back through Azure, and the four comparators are re-evaluated here so every contrast stays on one cluster.
This PR adds two-pass support to every tier-A harness behind an explicit flag (default single pass unchanged), a per-image cost measurement, a harness reproduction check, the fixed decision readout, and this spec.

## Question and hypothesis

SMA-58's Arm S trains a native model's single pass toward a two-pass path through the same weights: the single pass's final image rows are spliced back in and read by a second pass as plain tokens.
SMA-59's S-own gives that second pass its own norm gains and a 2.2M-parameter image-row connector.
Both two-pass paths have only been scored on COCO-1000 caption NLL (seed 42, final checkpoints, EOS excluded):

| Model           | COCO NLL | Fraction of G closed |
| --------------- | -------: | -------------------: |
| N-dist          |  4.86274 |                      |
| X-dist          |  4.56560 |      1 (G = 0.29714) |
| S, single       |  4.82302 |                0.134 |
| S, two-pass     |  4.65668 |                0.693 |
| S-own, single   |  4.80887 |                0.181 |
| S-own, two-pass |  4.65865 |                0.687 |

On the benchmarks only the single passes have been measured, and there X-dist leads clearly on CAPEval and SugarCrepe but not on POPE:

| Model         | CAPEval C | CAPEval P | POPE AUROC (gray-ref., image only) | SugarCrepe (mean of subsets, pooled) | ImageNet-100 top-1 | ReCap-256 NLL |
| ------------- | --------: | --------: | ---------------------------------: | -----------------------------------: | -----------------: | ------------: |
| N-dist        |      41.1 |      40.6 |                       0.681, 0.665 |                         0.752, 0.756 |              0.167 |        1.3944 |
| X-dist        |      44.9 |      47.5 |                       0.675, 0.665 |                         0.787, 0.790 |              0.209 |        1.3642 |
| S, single     |      41.0 |      41.3 |                       0.712, 0.676 |                         0.750, 0.758 |              0.183 |        1.3949 |
| S-own, single |      43.0 |      39.6 |                       0.651, 0.679 |                         0.750, 0.758 |              0.190 |        1.3944 |

The owner defines "best" as best on the benchmarks, and the paper's next section, after "native is not really native; encode and read both need optimizing", needs to say what the two-pass result adds and how it differs from X-dist.
This experiment measures the two-pass path on every tier-A benchmark, against X-dist and against its own single pass, together with its inference cost and parameters.

Expected: the two-pass path closes a similar fraction of each benchmark's native-to-tower difference as of the COCO NLL gap (about two thirds), so it beats its own single pass on CAPEval P, SugarCrepe and ImageNet-100 and still trails X-dist there by a counting amount; on POPE, where X-dist does not lead, it matches X-dist.

## How the two-pass path differs from X-dist

The captain asked whether measuring the native model twice is any different from X-dist.
Structurally it is close to X-dist, and that is what makes the comparison informative.

| What                                | N-dist single pass                                                                     | Two-pass path of S / S-own                                                                                                                                                      | X-dist                                                                                                                            |
| ----------------------------------- | -------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------- |
| Encoding the image rows             | inside the LM, 28 layers: visual Q/K/V/O, the LM's FFN, image rows see only image rows | pass 1 is the model's own single pass, the same 28 layers and weights                                                                                                           | a separate 28-layer ARM-E tower: its own visual Q/K/V/O, norms, stem and readout, the LM's FFN (shared, `model.arm_e_shared_ffn`) |
| Reading the image rows              | text rows attend to the image rows of the same pass, at every depth                    | pass 2: the final image rows, rescaled to the stem's RMS, enter the LM as plain tokens on the text weights (1D RoPE, causal); S-own adds own norms and a residual MLP connector | the tower's readout passes an MLP connector and enters the LM as plain tokens on the text weights                                 |
| Parameters stored                   | 773.0M                                                                                 | 773.0M (S), 775.2M (S-own)                                                                                                                                                      | 952.6M, of which 176.2M are the tower's frozen text attention weights that no image row uses                                      |
| Parameters used                     | 773.0M                                                                                 | 773.0M (S), 775.2M (S-own)                                                                                                                                                      | 776.5M                                                                                                                            |
| Image-row FLOPs, minimal            | 231.9 GFLOPs per image (247 rows)                                                      | 456.5 GFLOPs (S), 457.6 (S-own)                                                                                                                                                 | 458.2 GFLOPs                                                                                                                      |
| Prefill FLOPs as the code runs them | 319.0 GFLOPs                                                                           | 550.5 GFLOPs (S), 551.6 (S-own)                                                                                                                                                 | 564.4 GFLOPs                                                                                                                      |
| Decode step                         | one LM pass per token                                                                  | the same                                                                                                                                                                        | the same                                                                                                                          |
| Trained by                          | caption CE of the single pass                                                          | single-pass CE + two-pass CE + KL(two-pass ‖ single), so every shared weight also serves the single pass                                                                        | caption CE through tower and LM only                                                                                              |

The parameter and FLOP rows are this PR's Tillicum smoke of `devtools/inference_cost.py` (first COCO-1000 image, 247 image rows, LM head excluded; the formal run repeats it over 100 images).
Minimal FLOPs run each row through only the weights it uses; the code as it runs today also evaluates each routed ARM-E projection's unused sibling, which the second row counts.

So the two-pass path and X-dist run the same computation on an image: 28 encoding layers with the visual Q/K/V/O and the shared FFN, then 28 reading layers that treat the encoded rows as plain tokens.
They use the same number of parameters to within 0.5%, because X-dist's tower also borrows the LM's FFN and its only private weights are the same 176M of visual attention the native model keeps inside the LM.
Both cost about twice the single pass's image-row compute and the same per decoded token.
What differs is training and a few interface details: the native model's weights must also make the single pass work (the same visual attention encodes the image while text reads it mid-depth, and the KL pulls the single pass toward the two-pass output), while X-dist's tower is trained only to be read; X-dist also has its own norms and readout on the encoder side, and a connector, where S has an RMS rescale and S-own has its own norms on the reader side plus a connector.

This gives the two contrasts a clean reading:

- **Two-pass minus single pass** holds weights and parameters fixed and adds only the encode-then-read schedule, at about 2x the image-row compute.
    It measures how much of the native model's benchmark deficit is the single pass's schedule (reading while still encoding) rather than missing capacity.
- **Two-pass minus X-dist** holds the computation, the dataflow and the parameter count fixed.
    What remains is the training objective (one set of weights serving both passes) plus the encoder-side norms, readout and connector.
    A two-pass path that matches X-dist says the native model already contains a tower-quality encoder and reader, and its single-pass deficit is a scheduling problem; a two-pass path that trails X-dist by a counting amount puts the rest of the gap on sharing the weights with the single pass, since no parameters or compute are missing.

## Design

### Arms

| Arm                             | Checkpoint (seed 42, step 22,667)                                                                                     | Path     | Source                          |
| ------------------------------- | --------------------------------------------------------------------------------------------------------------------- | -------- | ------------------------------- |
| `n-selfdistill-s42-twopass`     | SMA-58 `n-selfdistill`, `model.safetensors` sha256 `8725ac7878e1ab8d1d64303d9c0ae2469bff0d56c816962e347764d45b25a640` | two-pass | evaluated here                  |
| `n-selfdistill-own-s42-twopass` | SMA-59 `n-selfdistill-own`, sha256 `b07b2d169638e7ed4c5c2b6d49471c4d9594bdb096dab9bc729a4e7ed687b688`                 | two-pass | evaluated here                  |
| `n-selfdistill-s42`             | the same SMA-58 checkpoint                                                                                            | single   | re-evaluated here (single path) |
| `n-selfdistill-own-s42`         | the same SMA-59 checkpoint                                                                                            | single   | re-evaluated here (single path) |
| `n-dist-s42`                    | SMA-58 `n-dist`, sha256 `c0367b7a0ba3b1aa3da02e2ad860a3f4db29045b28a26cc3af011ed368c84d5c`                            | single   | re-evaluated here (single path) |
| `x-dist-s42`                    | SMA-58 `x-dist`, sha256 `bfae4cf9de5574ffa69bdbaaf266e31d7c0fe5e911db009e37cf0318851f3f48`                            | single   | re-evaluated here (single path) |

The checksums are the ones in the committed `checkpoints.json` records (`experiments/2026-10-24-route-selfdistill/results/<arm>/` and SMA-59's `results/n-selfdistill-own-s42/`); the run checks them before any job.
One seed, no extra seeds, no milestones.

### Benchmarks on the two-pass path

The full tier-A set the campaign arms used, with the same sets, prompts, decoding and statistics, so every number lines up with the existing `tier_a.json` files:

- COCO-1000 caption-token NLL with the shuffled and blank gaps (`paper_heldout_score.py`).
- ReCap-256 NLL with the shuffled, gray and text-only gaps (`read_shock_score.py`); `text_blocked` is dropped on the two-pass path, where it equals the image condition by construction (the image_encoder mask keeps the first pass's image rows off the text, and the second pass has no text-image gate).
- CAPEval captions (greedy, 2,048 new tokens, SDPA math) and three judge passes, C and P (`eval_capeval_caption.py`).
- POPE statements, SugarCrepe pairs and zero-shot ImageNet-100 by caption likelihood (`likelihood_suite.py`), with their gray-image and text-only references.

Geometry and the ImageNet-100 centroid probe are skipped: they read the first pass's image rows, which are the single pass's, already measured.
Where a score needs a text-only forward (ReCap-256 `text_only`, the likelihood suite's text-only references), the two-pass model runs its second pass alone, as the training loss does for rows without an image; for S that is exactly the single pass's text forward, and for S-own it uses the teacher norms.

### What this PR adds to the harnesses

Before this PR only `paper_heldout_score.py` (COCO-1000) could score the two-pass path; the rest of tier A always ran the single pass.

| Harness                                                                 | Two-pass support                                                                                                                                                              |
| ----------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| model forward (`modeling_vlm.py`)                                       | already scored two-pass when `config.self_distill_eval_path == "two_pass"`; now also runs text-only rows on the second pass alone                                             |
| `model.generate` (`modeling_vlm.py`)                                    | new: the prefill runs the single pass, then the second pass into the KV cache; decode steps run on the second pass                                                            |
| `vlm.inference.eval.set_self_distill_eval_path`                         | new: the one switch every harness uses; refuses `two_pass` on a checkpoint without `model.self_distill`                                                                       |
| `paper_heldout_score.py`                                                | `--self-distill-path` (unchanged behavior, now through the switch)                                                                                                            |
| `read_shock_score.py`, `likelihood_suite.py`, `eval_capeval_caption.py` | new `--self-distill-path {single,two_pass}`, default `single`                                                                                                                 |
| `eval_tier_a.slurm`, `eval_tier_a.sh`                                   | new `SELF_DISTILL_PATH=two_pass` passes the flag to every benchmark and skips geometry and the centroid probe; unset leaves every command as it was                           |
| `devtools/two_pass_harness_check.py`                                    | new: scores the first COCO-1000 pairs through all four routes (COCO scorer, ReCap scorer, likelihood suite, forced decoding through `generate`) against a committed COCO file |
| `devtools/inference_cost.py`                                            | new: parameters by group, measured and minimal prefill FLOPs, and median prefill, decode-step and scoring times per image, for several arms in one GPU job                    |

### Fairness and anchors

- **One cluster for every contrast.**
    Every number the readout compares is measured here, on Tillicum, at the approved commit: the two two-pass arms and a rerun of all four comparators' single-path tier A (N-dist, X-dist, S, S-own) from the same checkpoint files.
    That removes the cross-cluster question entirely, including for CAPEval, whose greedy 2,048-token captions can drift between GPU types even when the scores agree.
- **Same code on the compared paths.**
    The default single-pass path is unchanged: the new branches run only when the switch says `two_pass`, `tests/test_self_distill_two_pass_eval.py` checks that the single path never enters the second pass, and the smoke below reproduces the committed single-pass COCO rows exactly through every harness.
- **Anchor 1, the harnesses (before the tier-A jobs).**
    `two_pass_harness_check.py --limit 100` on both checkpoints and both paths against the committed COCO-1000 files: the COCO, ReCap and likelihood routes must reproduce every committed per-image NLL within 1e-4 nats, and forced decoding through `generate` within 0.005 nats on the 100-pair aggregate.
    The smoke at 50 pairs was exact to 1.1e-6 for the first three and within 0.0005 (two-pass) and 0.0017 (single) for forced decoding; a failure stops the run and goes to firstmate.
- **Anchor 2, reproduction of the merlin records.**
    Each rerun comparator's `tier_a.json` is checked against its committed merlin one (`readout.py --committed`, from `assemble_comparators.sh`): every COCO-1000, ReCap-256, POPE, SugarCrepe and ImageNet-100 headline within 0.001, and CAPEval C and P within the 2.0 pp margin below.
    The two-pass COCO-1000 rows must also equal the committed SMA-58 and SMA-59 two-pass files (caption NLL 4.65668 and 4.65865), as the smoke's full rescoring already did, row for row.
    A scoring metric outside its tolerance stops the readout and goes to firstmate; a CAPEval mismatch is reported, and the within-Tillicum contrasts stand, since they no longer depend on the merlin captions.

### Cost

Everything runs on Tillicum's `gpu-h200-mig` partition (one 1g.18gb slice, 1 CPU, 30 GB per GPU job; the smoke peaked at 2.3 GB of GPU memory), account `video`, QoS `normal`; judge passes and the summaries run as CPU-only jobs (the profile's `api` shape), never inside a GPU allocation.

| Item                                                             | MIG-slice hours (estimate) | Basis                                                                                                                                                                      |
| ---------------------------------------------------------------- | -------------------------: | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Anchor 1: four harness checks on 100 pairs, one job              |                  about 0.3 | the smoke's 50-pair checks took about 1 minute each                                                                                                                        |
| Two-pass tier A, two checkpoints (scores and captions)           |                    about 5 | single-pass scores take 63 MIG-min (docs/evaluation-harnesses.md), about 1.6x for two image passes less geometry; captions at the single pass's decode cost, 50-60 MIG-min |
| Single-path tier A rerun, four comparators (scores and captions) |                    about 8 | as above, single pass                                                                                                                                                      |
| Inference cost, six arm-paths on 105 images, one job             |                  about 0.3 | the smoke took 2 minutes for five arm-paths on 23 images                                                                                                                   |
| Total                                                            |                   about 14 | about 2 full-H200 hours at 1/7 of the rate each; plus 18 CAPEval judge passes (6 arms x 3) as CPU jobs                                                                     |

## Run

Environment: cluster profile `tillicum` ([docs/clusters/tillicum.md](../../docs/clusters/tillicum.md)), the `small-vlm-t214` venv (torch 2.14.1, transformers 5.19.0), H200 MIG 1g.18gb slices; launch from a checkout at `commit`.
The four final checkpoints were fetched on the login node from their committed `checkpoints.json` records (every file's sha256 verified) into `/gpfs/scrubbed/jiawei/svlm-twopass-bench/returned/seed/<id>/<run>/checkpoint-22667/`; no GPU job downloads anything.
X-dist's `config.json` records its Stage-1 tower at its merlin path, which `relocate_recorded_checkpoint` does not map, so X-dist is read through `xdist-tillicum/checkpoint-22667/`: symlinks to the fetched files plus a copy of `config.json` whose `vision_config.armc_checkpoint` names Tillicum's copy of the same Stage-1 checkpoint (only its manifest is read; the weights are the fetched `model.safetensors`).

```bash
REPO=$PWD; source devtools/cluster_env.sh
ROOT=/gpfs/scrubbed/jiawei/svlm-twopass-bench/run; export VLM_LOG_DIR=$ROOT/logs VLM_EXPERIMENT=2026-11-06-twopass-benchmarks
CK=/gpfs/scrubbed/jiawei/svlm-twopass-bench
S=$CK/returned/seed/2026-10-24-route-selfdistill/n-selfdistill-s42/checkpoint-22667
OWN=$CK/returned/seed/2026-10-31-selfdistill-own-teacher/n-selfdistill-own-s42/checkpoint-22667
NDIST=$CK/returned/seed/2026-10-24-route-selfdistill/n-dist-s42/checkpoint-22667
XDIST=$CK/xdist-tillicum/checkpoint-22667
sha256sum $S/model.safetensors $OWN/model.safetensors $NDIST/model.safetensors $XDIST/model.safetensors  # must equal Design, Arms
# One MIG-slice job running a Python command in the venv.
gpu() { devtools/submit.sh eval --time="$1" --wrap "cd $REPO && source $VLM_VENV/bin/activate && export PYTHONPATH=src:devtools && ${*:2}"; }
REF58=experiments/2026-10-24-route-selfdistill/results
SMA59=origin/exp/sma-59-2026-10-31-selfdistill-own-teacher:experiments/2026-10-31-selfdistill-own-teacher/results
mkdir -p $ROOT/ref && git show $SMA59/n-selfdistill-own-s42-twopass/coco1000-22667.json.gz > $ROOT/ref/own-twopass.json.gz
git show $SMA59/n-selfdistill-own-s42/coco1000.json.gz > $ROOT/ref/own-single.json.gz
```

```bash
# Anchor 1: every harness reproduces the committed COCO-1000 rows, both checkpoints, both paths (one job).
C="python -u devtools/two_pass_harness_check.py"
gpu 01:00:00 "$C $S $REF58/n-selfdistill-s42-twopass/coco1000-22667.json.gz $ROOT/anchor/s-two_pass.json --limit 100 && \
  $C $S $REF58/n-selfdistill-s42/coco1000.json.gz $ROOT/anchor/s-single.json --self-distill-path single --limit 100 && \
  $C $OWN $ROOT/ref/own-twopass.json.gz $ROOT/anchor/own-two_pass.json --limit 100 && \
  $C $OWN $ROOT/ref/own-single.json.gz $ROOT/anchor/own-single.json --self-distill-path single --limit 100"
# The two-pass tier A of both checkpoints (scores and captions on MIG, three judge passes and the summary on CPU).
for ARM in n-selfdistill-s42:$S n-selfdistill-own-s42:$OWN; do
  SELF_DISTILL_PATH=two_pass devtools/eval_tier_a.sh ${ARM#*:} $ROOT/eval/${ARM%%:*}-twopass \
    --name 2026-11-06-twopass-benchmarks-${ARM%%:*}-twopass --time=05:00:00
done
# The comparators' single-path tier A at the same commit on the same cluster.
for ARM in n-dist-s42:$NDIST x-dist-s42:$XDIST n-selfdistill-s42:$S n-selfdistill-own-s42:$OWN; do
  devtools/eval_tier_a.sh ${ARM#*:} $ROOT/eval/${ARM%%:*} --name 2026-11-06-twopass-benchmarks-${ARM%%:*} --time=05:00:00
done
# Inference cost: every arm-path in one job on one slice.
gpu 01:00:00 python -u devtools/inference_cost.py --images 100 --output $ROOT/cost/inference-cost.json --arm n-dist=$NDIST \
  --arm s-single=$S --arm s-two-pass=$S@two_pass --arm s-own-single=$OWN --arm s-own-two-pass=$OWN@two_pass --arm x-dist=$XDIST
```

After every job completes (a CPU job in the venv):

```bash
experiments/2026-11-06-twopass-benchmarks/assemble_comparators.sh $ROOT/committed
experiments/2026-11-06-twopass-benchmarks/compare.sh $ROOT/eval $ROOT/committed $ROOT/comparisons
for ARM in n-dist-s42 x-dist-s42 n-selfdistill-s42 n-selfdistill-own-s42 n-selfdistill-s42-twopass n-selfdistill-own-s42-twopass; do
  uv run --no-sync python devtools/experiments.py collect 2026-11-06-twopass-benchmarks $ARM $ROOT/eval/$ARM
done
uv run --no-sync python devtools/experiments.py collect 2026-11-06-twopass-benchmarks comparisons $ROOT/comparisons
uv run --no-sync python devtools/experiments.py collect 2026-11-06-twopass-benchmarks anchor $ROOT/anchor
uv run --no-sync python devtools/experiments.py collect 2026-11-06-twopass-benchmarks cost $ROOT/cost
```

## Expected outputs

- Tier A per arm under `$ROOT/eval/<arm>/`: `coco1000.json`, `recap256.jsonl`, `likelihood/{pope,sugarcrepe,imagenet100_zeroshot}.json[l]`, `capeval-captions.json`, `judge/pass-{1,2,3}/`, `tier_a.json` (the single-path comparators also `geometry.json` and `centroid_probe.json`).
- Anchor reports under `$ROOT/anchor/`, the cost report `$ROOT/cost/inference-cost.json`, and every paired comparison plus `readout.json` and `readout.md` under `$ROOT/comparisons/`, all collected into `results/`.
- No checkpoints: nothing is trained, and `return_checkpoints` is empty.

## Evaluation plan

### Readouts

| Readout                                                                                                                 | How                                                                                      |
| ----------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------- |
| **Primary:** per benchmark, two-pass minus X-dist and two-pass minus the same checkpoint's single pass                  | `compare.sh`: `eval_stats.py compare` per pair, then `readout.py` applies the rule below |
| Fraction of each benchmark's N-dist-to-X-dist difference the two-pass path closes, where that difference counts         | `readout.py`, point estimate                                                             |
| Per image: parameters stored and used, minimal and measured prefill FLOPs, median prefill, decode-step and scoring time | `inference_cost.py`, all six arm-paths in one MIG-slice job                              |
| Captions at the 2,048-token cap and looping captions                                                                    | `capeval-caption-stats.json`, against the single passes'                                 |

The benchmarks and their intervals, as in the existing tier-A summaries: COCO-1000 caption NLL and its shuffled gap (paired image bootstrap, 10,000 draws, seed 20261014, identical 1,000 keys); ReCap-256 NLL and shuffled gap (paired image bootstrap); CAPEval C and P (two-level paired bootstrap over images and the three judge passes); POPE AUROC (gray-referenced, image-only and text-referenced; paired image-cluster bootstrap, 2,000 draws); SugarCrepe pooled accuracy (paired over the 7,511 pairs; the mean over subsets is reported beside it); ImageNet-100 zero-shot top-1 (paired over the 1,000 images).
COCO's blank gap and ReCap's gray gap are reported as diagnostics without a better direction, since the gray image is not a neutral reference for tower arms (docs/evaluation-harnesses.md).

### Decision rule

Fixed before launch and implemented in [readout.py](readout.py).
For each benchmark and each two-pass arm, the paired difference d (two-pass minus the comparator) with its 95% CI is classified, with the sign taken so that positive is better for the two-pass arm:

- **better** or **worse**: the CI excludes zero and |d| is at least the margin.
- **matches**: neither, and the CI's unfavourable end stays within the margin.
- **unresolved**: neither, and the CI reaches past the margin on the unfavourable side; an unresolved benchmark is reported as such, not as a match.

| Benchmark                           | Margin     | Why                                                                                                                             |
| ----------------------------------- | ---------- | ------------------------------------------------------------------------------------------------------------------------------- |
| COCO-1000 caption NLL, shuffled gap | 0.012 nats | twice the E1.1 0.6B within-arm seed spread of the primary metric (0.0059, owner-confirmed in SMA-23), as SMA-58 and SMA-59 used |
| ReCap-256 NLL, shuffled gap         | 0.003 nats | twice E1.1's largest N-dist or X-dist seed spread of ReCap-256 NLL (0.0014)                                                     |
| CAPEval C, P                        | 2.0 pp     | E1.1's seed spread reached 1.0 pp (C), and the same seed re-run in SMA-58 moved N-dist and X-dist by 1.5-2.3 pp                 |
| POPE AUROC (each reference)         | 0.01       | about the half-width of one arm's 95% CI (no seed yardstick exists for the likelihood suite)                                    |
| SugarCrepe pooled accuracy          | 0.01       | about the half-width of one arm's 95% CI over 7,511 pairs                                                                       |
| ImageNet-100 zero-shot top-1        | 0.02       | about the half-width of one arm's 95% CI over 1,000 images                                                                      |

The intervals include image (and judge-pass) resampling, not training-seed variation: every arm is one seed, which this experiment does not change.

What each outcome says, stated in the Results as "two-pass matches or beats X-dist on ..., trails it on ...":

| Outcome                                                                                      | What it means for the paper and next steps                                                                                                                                                                                                                                                                                               |
| -------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Two-pass matches or beats X-dist on most benchmarks, CAPEval C and P included                | The native model holds a tower-quality encoder and reader in the same parameters and compute; its single-pass deficit is the schedule of encoding and reading in one pass. The paper can say the native model is not short of capacity, and the next work is a single-pass schedule (or two-pass inference) rather than more parameters. |
| Two-pass is better than its single pass but worse than X-dist on most benchmarks, as on COCO | Encode-then-read accounts for the larger part of the tower's advantage; the rest, at equal parameters and compute, comes from training one set of weights for both passes (and the encoder-side norms and connector). The paper states both parts with their fractions per benchmark.                                                    |
| Two-pass is not better than its single pass on the benchmarks despite COCO                   | The COCO NLL gain does not carry over to the benchmarks; the two-pass result is a likelihood effect and the paper should not lean on it for "best on the benchmarks".                                                                                                                                                                    |
| S-own's two-pass differs from S's on a benchmark by a counting amount                        | Reported per benchmark; their COCO NLL did not differ (+0.002 [-0.003, +0.007]), so a benchmark difference would point at the teacher's norms and connector rather than likelihood.                                                                                                                                                      |

## Verification before approval

On Tillicum at this PR's head (smoke and tests only; no formal job before approval), with the four final checkpoints fetched on the login node from Azure by their committed records (every file's sha256 verified, now under `/gpfs/scrubbed/jiawei/svlm-twopass-bench/returned/seed/`):

- **CPU tests** (Slurm CPU job): `tests/test_self_distill_two_pass_eval.py`, `tests/test_route_selfdistill.py`, `tests/test_eval_tier_a_workers.py` and `tests/test_inference.py` passed after regenerating `templates/modeling_vlm.py.j2`; on a MIG slice the same files plus the registry and launcher-contract tests gave 193 passed, 1 skipped (`lmms_eval` not installed), CUDA flex tests included; the full suite and lint are in the PR body.
    The new tests check that cached two-pass generation reproduces the teacher-forced two-pass logits step by step (both teachers, cached and uncached), that text-only rows run the second pass alone, that the single path never enters the second pass, and that only self-distilled checkpoints accept `two_pass`.
- **Harness check** (MIG slice, first 50 COCO-1000 pairs, both checkpoints, both paths): the COCO, ReCap and likelihood routes reproduced the committed per-image NLLs to at most 1.1e-6 nats (COCO exactly); forced decoding through `generate` came within 0.0005 nats of the two-pass aggregate, the same size as the single path's 0.0010-0.0017.
- **Full two-pass COCO-1000** (MIG slice): rescoring all 1,000 pairs gave caption NLL 4.656679522 (S) and 4.658651821 (S-own), every row equal to the committed files.
- **Tier-A launcher** (`SELF_DISTILL_PATH=two_pass LIMIT=3 PASSES=1 devtools/eval_tier_a.sh`, S-own): scores, captions, one judge pass and the summary completed; ReCap-256 and the likelihood suite passed their parity validations on the two-pass path (1.63275 vs 1.63275, 4.43520 vs 4.43520).
- **Readout pipeline** (CPU job): `assemble_comparators.sh`, `compare.sh` and the anchor check on the committed records reproduced SMA-59's own-teacher minus X-dist, +0.0931 [+0.0787, +0.1076].
- **Cost** (MIG slice, 20 images): the parameter and FLOP rows in the comparison table above; median prefill 36 ms for the single pass, 62 ms two-pass, 61 ms X-dist, and a 17-18 ms decode step for all.

## Results

At the same parameters and the same image-row compute as X-dist, the two-pass path matches X-dist on SugarCrepe and on POPE scored by the image alone, beats it on POPE with the gray and text-only references, and trails it on COCO-1000 and ReCap-256 caption NLL and on zero-shot ImageNet-100; on CAPEval it is about 2.4 pp behind on C (unresolved for both teachers) and behind on P (unresolved for S, a counting -3.5 pp for S-own).
Against its own single pass it is better on COCO, ReCap, SugarCrepe and CAPEval P (both teachers) and on CAPEval C for S, so most of the native-to-tower difference on caption likelihood and compositional matching comes from encoding first and reading after, while ImageNet-100 zero-shot does not move (or gets worse) and stays behind the tower.

All six arms were scored on Tillicum (H200 MIG slices) at the approved commit a2b62c35, one seed, final checkpoints; every contrast below is within this one run.
Readout and every paired comparison: [readout.md](results/comparisons/readout.md), [readout.json](results/comparisons/readout.json); per-arm tier A in `results/<arm>/tier_a.json`.

### Benchmarks

| Arm                  | COCO NLL ↓ | COCO shuffled gap | ReCap NLL ↓ | CAPEval C | CAPEval P | POPE AUROC (gray-ref., image only) | SugarCrepe (pooled, mean of subsets) | ImageNet-100 top-1 |
| -------------------- | ---------: | ----------------: | ----------: | --------: | --------: | ---------------------------------: | -----------------------------------: | -----------------: |
| N-dist               |     4.8627 |            0.7626 |      1.3944 |      41.5 |      41.0 |                       0.680, 0.664 |                         0.757, 0.751 |              0.170 |
| X-dist               |     4.5656 |            1.1017 |      1.3642 |      46.8 |      45.6 |                       0.674, 0.665 |                         0.793, 0.789 |              0.211 |
| S, single            |     4.8230 |            0.8275 |      1.3949 |      40.9 |      40.5 |                       0.712, 0.676 |                         0.757, 0.749 |              0.187 |
| **S, two-pass**      |     4.6567 |            1.0359 |      1.3775 |      44.4 |      43.3 |                       0.715, 0.667 |                         0.791, 0.790 |              0.158 |
| S-own, single        |     4.8089 |            0.8322 |      1.3944 |      43.3 |      37.6 |                       0.650, 0.679 |                         0.758, 0.750 |              0.186 |
| **S-own, two-pass**  |     4.6587 |            1.0434 |      1.3768 |      44.4 |      42.1 |                       0.685, 0.670 |                         0.790, 0.789 |              0.176 |

### Decision readout (paired 95% CI, verdict by the pre-registered rule)

| Benchmark                     | S two-pass − X-dist              | S two-pass − S single            | S-own two-pass − X-dist          | S-own two-pass − S-own single    | Fraction of N-to-X closed (S, S-own) |
| ----------------------------- | -------------------------------- | -------------------------------- | -------------------------------- | -------------------------------- | -----------------------------------: |
| COCO-1000 caption NLL         | +0.091 [+0.077, +0.106] worse    | −0.166 [−0.192, −0.140] better   | +0.093 [+0.079, +0.108] worse    | −0.150 [−0.175, −0.126] better   |                           0.69, 0.69 |
| COCO-1000 shuffled gap        | −0.066 [−0.085, −0.047] worse    | +0.208 [+0.183, +0.233] better   | −0.058 [−0.078, −0.039] worse    | +0.211 [+0.186, +0.236] better   |                           0.81, 0.83 |
| ReCap-256 NLL                 | +0.013 [+0.012, +0.015] worse    | −0.017 [−0.019, −0.016] better   | +0.013 [+0.011, +0.014] worse    | −0.018 [−0.019, −0.016] better   |                           0.56, 0.58 |
| ReCap-256 shuffled gap        | −0.043 [−0.046, −0.040] worse    | +0.033 [+0.030, +0.036] better   | −0.041 [−0.045, −0.038] worse    | +0.033 [+0.030, +0.036] better   |                           0.17, 0.21 |
| CAPEval C (pp)                | −2.4 [−4.8, +0.0] unresolved     | +3.5 [+1.0, +5.9] better         | −2.4 [−4.8, +0.2] unresolved     | +1.1 [−1.5, +3.8] matches        |                           0.54, 0.55 |
| CAPEval P (pp)                | −2.2 [−5.0, +0.5] unresolved     | +2.8 [+0.0, +5.4] better         | −3.5 [−6.2, −0.8] worse          | +4.5 [+1.6, +7.4] better         |                           0.51, 0.23 |
| POPE AUROC, gray-referenced   | +0.041 [+0.031, +0.051] better   | +0.003 [−0.004, +0.011] matches  | +0.011 [+0.003, +0.019] better   | +0.034 [+0.023, +0.046] better   |      X-dist does not lead N-dist |
| POPE AUROC, image only        | +0.003 [−0.002, +0.007] matches  | −0.009 [−0.014, −0.004] unresolved | +0.006 [+0.001, +0.010] matches | −0.009 [−0.014, −0.004] unresolved |   X-dist does not lead N-dist |
| POPE AUROC, text-referenced   | +0.026 [+0.019, +0.033] better   | −0.008 [−0.013, −0.003] unresolved | +0.026 [+0.020, +0.033] better | −0.007 [−0.013, −0.002] unresolved |   X-dist does not lead N-dist |
| SugarCrepe accuracy (pooled)  | −0.002 [−0.007, +0.004] matches  | +0.034 [+0.027, +0.041] better   | −0.003 [−0.008, +0.003] matches  | +0.032 [+0.025, +0.039] better   |                           0.95, 0.92 |
| ImageNet-100 zero-shot top-1  | −0.053 [−0.070, −0.037] worse    | −0.029 [−0.047, −0.012] worse    | −0.035 [−0.052, −0.018] worse    | −0.010 [−0.027, +0.007] unresolved |                         −0.29, 0.15 |

Between the two teachers' two-pass paths (S-own − S) nothing differs by a counting amount except POPE's gray-referenced AUROC (−0.030 [−0.039, −0.022]); their caption NLLs agree (+0.002 [−0.003, +0.007]), as on merlin.
The two-pass captions hit the 2,048-token cap and loop about as often as the single passes' (S 25 and 39 of 300 against 33 and 47 single; S-own 37 and 45 against 21 and 37 single; X-dist 21 and 42).

### Inference cost per image

One MIG slice, one job, the first 100 COCO-1000 images after 5 warm-up images (about 250 image rows each), bf16, SDPA math; [inference-cost.json](results/cost/inference-cost.json).

| Arm-path        | Parameters used | Image-row FLOPs, minimal (first image) | Prefill FLOPs as run | Prefill (ms) | Decode step (ms) | Scoring forward (ms) |
| --------------- | --------------: | -------------------------------------: | -------------------: | -----------: | ---------------: | -------------------: |
| N-dist          |          773.0M |                                  231.9 G |              319.0 G |         36.0 |             17.9 |                 36.7 |
| S single        |          773.0M |                                  231.9 G |              319.0 G |         36.1 |             17.8 |                 36.7 |
| S two-pass      |          773.0M |                                  456.5 G |              550.5 G |         62.0 |             18.3 |                 66.2 |
| S-own two-pass  |          775.2M |                                  457.6 G |              551.6 G |         61.8 |             18.4 |                 66.2 |
| X-dist          |          776.5M |                                  458.2 G |              564.4 G |         60.0 |             16.9 |                 61.0 |

The two-pass path costs X-dist's compute and parameters: 1.7x the single pass's prefill time and FLOPs, the same decode step (X-dist's is 1 ms faster, since its LM has no routed visual experts), and 0.3% fewer parameters in use than X-dist (whose 952.6M stored include 176.2M of tower text attention no image row uses).
Wall times are a 1/7 H200 slice's; ratios are what carries over.

### Anchors

- **Harnesses (anchor 1):** on 100 COCO-1000 pairs, both checkpoints and both paths, the COCO, ReCap and likelihood routes reproduced the committed per-image NLLs within 1e-6 nats (COCO exactly) and forced decoding through `generate` within 0.0011-0.0022 nats; [results/anchor/](results/anchor/).
- **Reproduction of the merlin records (anchor 2):** the rerun comparators reproduce every committed COCO-1000, ReCap-256 and centroid number exactly, and CAPEval C and P within the 2.0 pp margin (largest: X-dist P −1.91, S-own P −2.00).
    Six likelihood headlines miss the pre-registered 0.001 tolerance: ImageNet-100 top-1 by +0.003, +0.002, +0.004 and −0.004 (3, 2, 4 and 4 of 1,000 images), X-dist's SugarCrepe pooled accuracy by +0.0023 and its gray-referenced POPE AUROC by −0.0010.
    The likelihood suite scores in batched bf16, and its own parity validation on the same text already differs between the clusters (X-dist 4.73405 on merlin, 4.73155 here), so these are rank flips of borderline items from GPU numerics; the tolerance assumed the determinism only the math-SDPA COCO scorer and fp32 ReCap scorer have.
    Every deviation is at most a quarter of that benchmark's margin, and no contrast above uses a merlin number, but the rule sends a missed tolerance to firstmate, so firstmate accepted the results as they stand on 2026-11-07 (Log).

## Log

- 2026-11-06: proposed by firstmate (svlm-twopass-bench) as SMA-64, after the captain approved benchmarking the two-pass path and asked how it differs from X-dist ("可以, 你可以安排一下, 但是测两遍和 X-dist 有什么区别吗?").
    One seed, evaluation only.
- 2026-11-06: the owner moved the run to Tillicum ("这个评估你自己提交 tillicum 就可以吧, 这个感觉不用 seed 去做"): runner `tillicum` (the `runner:seed` label removed from SMA-64), MIG slices, checkpoints staged on the login node, and the four comparators re-evaluated here so no contrast crosses clusters.
    No formal GPU job is submitted before the issue is Approved.
- 2026-11-06: approved. SMA-64 moved to Approved in Linear (owner: "可以, 那我们测一下这个吧"); `sync` recorded the PR head a2b62c359a1b39b255307bf923b2731c4efc783b (the pre-commit bot's table formatting of this README on top of ef1ad390) as `commit:`.
    Launched from the worktree at that code (`git diff --name-only a2b62c35 HEAD -- . ':!experiments'` empty) with the Run section's commands: the anchor job, the two two-pass and four single-path tier-A evaluations (scores and captions on MIG slices, judges and summaries as CPU jobs) and the cost job, 26 jobs in all; the four checkpoints' sha256 matched the Arms table.
- 2026-11-06: anchor job 425268 failed after its first check (S, two-pass, 100 pairs: COCO exact, ReCap and likelihood within 1e-6 nats per image, forced decoding within 0.0011): the Run section's `gpu()` set `PYTHONPATH` for the first command of its `&&` chain only, so the second check imported the main checkout's `vlm`. The wrapper now exports it; the other three checks were resubmitted as 425294. The tier-A jobs export `PYTHONPATH` themselves and the cost job is a single command, so neither was affected.
- 2026-11-07: all 26 jobs completed (scores 61-94 min and captions 75-89 min per arm on one MIG slice, judges 33-36 min each on CPU, cost 9 min, anchor 4 min); `compare.sh` ran as a CPU job and the results were collected into `results/`.
    The merlin-reproduction anchor missed its 0.001 tolerance on six likelihood headlines (bf16 GPU numerics, at most a quarter of any margin; see Results, Anchors); per the rule, acceptance went to firstmate as the TL;DR's `needs_decision`.
- 2026-11-07: firstmate accepted the results as they stand (option a): the six likelihood deviations are bf16 batched-scorer rank flips of borderline items, at most a quarter of any margin, every contrast is within this one Tillicum run, and COCO-1000, ReCap-256 and the centroid probe reproduce the merlin records exactly. `needs_decision` cleared.
