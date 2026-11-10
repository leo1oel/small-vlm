---
id: 2026-11-10-three-pass
title: Three passes, extra image-row passes before the two-pass path's reading pass (S-own, S)
# proposed -> approved -> running -> results -> done, or abandoned (docs/experiment-workflow.md)
status: results
owner: firstmate (svlm-three-pass)
# The agent that launches it once approved. The runner:<name> label on the Linear issue wins over this field; empty means tillicum, the captain's own agent (docs/experiment-workflow.md#runners).
runner: tillicum
question: Does a third pass over the image rows before the reading pass (re-encoding on the image weights, or an image-only pass on the text weights) improve the two-pass models S-own and S at inference, and what does each extra pass cost?
pr: https://github.com/leo1oel/small-vlm/pull/109
# Linear issue (e.g. SMA-12) where the captain discusses and approves; `new --from-linear`, `new --create-linear` or `link` fills it.
linear:
branch: fm/svlm-three-pass
# Full SHA the jobs run, recorded at approval. Later commits may only touch experiments/.
commit: d11d5978a169bc09833c4907d88ee9f7ddcd1f3f
config: none (evaluation only; the final checkpoints of SMA-59 S-own and SMA-58 S on their two-pass path)
launcher: experiments/2026-11-10-three-pass/run.sh <own|s> fit | coco <cond>... | recap <cond>... | cost <cond>..., then experiments/2026-11-10-three-pass/analyze.py
# The cluster profile the jobs run on (docs/clusters/<name>.md); required once launched.
cluster: tillicum
# Absolute path on the runner's cluster, normally $VLM_RUNS_ROOT/<id>.
output_root: /gpfs/scrubbed/jiawei/svlm-three-pass/run
gpu_budget: no training; two map fits, 20 scoring runs and one cost job on H200 MIG 1g.18gb slices, 3.16 slice-hours measured with tests and smoke (about 0.45 full-H200 hours)
# The Slurm jobs (or, off Slurm, launch ids) whose completion finishes the run; move superseded jobs to the Log.
jobs:
  - {id: 443503, arm: tests, kind: smoke}
  - {id: 443511, arm: lint, kind: smoke}
  - {id: 443510, arm: smoke, kind: smoke}
  - {id: 443528, arm: own-maps-e-t, kind: eval}
  - {id: 443529, arm: own-coco-raw, kind: eval}
  - {id: 443530, arm: own-recap-raw, kind: eval}
  - {id: 443531, arm: s-coco-recap-raw, kind: eval}
  - {id: 443532, arm: own-cost, kind: eval}
  - {id: 443586, arm: own-coco-ridge, kind: eval}
  - {id: 443587, arm: own-recap-ridge, kind: eval}
  - {id: 443692, arm: own-maps-e-t-tt, kind: eval}
  - {id: 443693, arm: own-coco-4pass, kind: eval}
  - {id: 443694, arm: own-recap-4pass, kind: eval}
result: "No: every extra pass is worse than two passes on S-own and S; the closest, T3 with its rows ridge-mapped back into the first pass's row space, gives up 0.013 [0.007, 0.019] nats of COCO content NLL (0.039 of G), raw T3 gives up 0.164 (S-own) and 0.247 (S), re-encoding on the image weights removes nearly all image dependence, four passes are worse than three, and each extra pass adds about half the two-pass image-row FLOPs."
# The TL;DR `sync` keeps at the top of the Linear issue, in plain words a researcher reads in 15 seconds: numbers with their interval, no job ids or internal arm names (docs/experiment-workflow.md#the-tldr).
tldr:
  question: The two-pass models run their weights twice over the image (encode, then read); does running a third pass over the image rows before reading make them better, without retraining?
  answer: "No. Of the four three-pass versions, the best, an extra text-weight pass whose output is mapped back by a fitted linear map, is still slightly worse than two passes (+0.013 [+0.007, +0.019] nats of COCO content NLL, 0.039 of the gap to the separate tower lost); without the map it loses 0.48 of the gap (S-own) and 0.73 (S), and re-encoding with the image weights wipes out image use (image dependence 0.013 against 1.139). A fourth pass is worse again. Each extra pass costs about 50% more image-row compute."
  meaning: "Two passes is where an untrained schedule stops paying: the reading pass only reads rows shaped like the first pass's output, and any extra pass moves them away from that, so a recursive schedule would have to be trained to help, not just run longer at inference."
  needs_decision:
  progress: "all jobs done"
  eta:
  setup:
    Checkpoints: S-own (SMA-59, own teacher, seed 42, 22,667 steps) and S (SMA-58, seed 42, 22,667 steps) on their two-pass path; no training
    Conditions: two-pass (committed), E2 (encode again on the image weights) and T3 (image-only pass on the text weights), each raw and through a ridge map back to the first pass's rows; 4-pass T4 (two text-weight passes) raw and mapped; S raw only
    Maps: fitted on 2,400 ImageNet-100 training images, ridge penalty chosen on 600 more, R² reported on 1,000 held-out validation images
    Metrics: COCO-1000 content-token NLL (primary) and caption-token NLL, image dependence (shuffled minus correct), ReCap-256 NLL and dependence; prefill FLOPs and wall time on 100 COCO images
    Statistics: 10,000 paired image bootstrap draws against two-pass, shares of G between the native baseline and the separate tower
    Compute: Tillicum, H200 MIG slices, 3.16 slice-hours
return_checkpoints: {steps: [], optimizer: false}
wandb:
  runs: {}
  report:
---

# Three passes: extra image-row passes before the two-pass path's reading pass

## Question and hypothesis

The two-pass models S (SMA-58) and S-own (SMA-59) are trained with exactly two passes over the same weights.
Pass 1 is the native single pass; its final image rows (image-specific Q/K/V/O, bidirectional attention among one image's rows, which see only their own image) are rescaled to the stem RMS, plus S-own's teacher connector, and spliced in as plain causal tokens for pass 2, the reading pass on the text weights (`src/vlm/config/config_schema.py`, `SelfDistillConfig`; `src/vlm/models/modeling_vlm.py`, `self_distill_two_pass_embeds` and `plain_reader_pass`).
The captain asked whether the model can run over itself three times instead of two, which nobody had tried at inference, and which also answers why the schedule stops at two.
Firstmate's prior was that an untrained third pass does not help, for two reasons.
Rows from a distribution the reader never saw collapse it: C1's B0, which inserted the first pass's raw rows at layer 15, lost 0.908 of G (`experiments/2026-11-09-c1-twopass-split/README.md`).
And feeding S's reading pass a better encoding, X-dist's mapped rows, gained only 0.004 nats (`/gpfs/projects/krishna/jiaweigu/firstmate/data/svlm-thesis-evidence/report.md`, section 4).

## Design

Every condition ends with the committed splice and reading pass; only what the splice reads changes.
The conditions are `--extra-passes <schedule>[-ridge]` on `devtools/paper_heldout_score.py`, `devtools/read_shock_score.py` and `devtools/inference_cost.py` (`devtools/extra_passes.py`); unset, the scorers' outputs are unchanged, and the two-pass rows below reproduce the committed ones exactly.

| Condition | Passes | Between pass 1 and the reading pass                                                                                       | Rows the splice reads                  |
| --------- | ------ | ------------------------------------------------------------------------------------------------------------------------- | -------------------------------------- |
| two-pass  | 2      | nothing (committed path)                                                                                                  | pass 1's final rows                    |
| E2 raw    | 3      | `e`: pass 1's machinery again (image weights, image_encoder mask, 2D image RoPE) on pass 1's rows rescaled to stem RMS    | the `e` pass's final rows              |
| E2 ridge  | 3      | as E2 raw                                                                                                                 | those rows through a ridge map (below) |
| T3 raw    | 3      | `t`: the reading pass's machinery (text weights, teacher norms, causal, 1D RoPE) on the committed splice of pass 1's rows | the `t` pass's final image rows        |
| T3 ridge  | 3      | as T3 raw                                                                                                                 | those rows through a ridge map         |
| T4 raw    | 4      | `tt`: two `t` passes                                                                                                      | the second `t` pass's final image rows |
| T4 ridge  | 4      | as T4 raw                                                                                                                 | those rows through a ridge map         |

A `t` pass is the reading pass itself restricted to image rows: image rows come first and attend causally, so they never see text, and one `t` pass's rows are exactly the committed reading pass's own final image rows (`tests/test_extra_passes.py`, `test_one_t_step_reads_the_committed_reading_pass_image_rows`).
So T3 literally runs the model's reading pass over itself again, and T4 twice.
Each extra pass reruns the backbone call with pass 1's own arguments and live state over the whole sequence and keeps only its image rows, so the e and t steps are exactly pass 1 and the reading pass with new image-row inputs (`tests/test_extra_passes.py` composes every schedule by hand from the committed pieces and checks both scorer routes).
"Raw" hands the last pass's rows to the splice as they are, which rescales them to stem RMS (and applies S-own's connector).
"Ridge" first maps them into pass 1's final-row space with an affine ridge map, C1's procedure (`devtools/extra_passes_fit.py`): the first 30 ImageNet-100 training images per class, 24 to fit (2,400) and 6 to choose the penalty (600), plus the first 10 validation images per class (1,000) held out, each read with "A photo"; every image row is used, the sink included, since every row is replaced.
The 4-pass version was run for T, the better three-pass variant.
S was run raw only (two-pass, E2, T3), as the spec allowed when cheap; its ridge conditions were not run.
The spec's ImageNet-100 top-1 and SugarCrepe were conditional on a variant beating two-pass on COCO, which none did, so they were not run.

Metrics, analysis and intervals are C1's (`experiments/2026-11-09-c1-twopass-split/analyze.py`, imported by `experiments/2026-11-10-three-pass/analyze.py`):

- Content-token NLL (primary): COCO-1000 correct-image NLL over every non-EOS target but the last.
- Caption-token NLL: COCO-1000 correct-image NLL over every non-EOS target.
- Image dependence: COCO-1000 content NLL with a shuffled image minus with the correct one.
- ReCap NLL and ReCap dependence: ReCap-256 correct-image NLL over caption[1:] plus EOS (tier A's ReCap NLL), and shuffled minus correct.

Share of G is (N-dist − condition) / (N-dist − X-dist), with the sign flipped for dependence, from the committed N-dist and X-dist scorings (C1's `results/reference/` content-token files and SMA-64's ReCap files in `experiments/2026-11-06-twopass-benchmarks/results/`).
Every interval is a 95% interval over 10,000 paired image bootstrap draws (seed 20261002, the same draws for every condition and both references), and contrasts are paired against the same model's two-pass row.

## Run

Environment: cluster `tillicum` ([`docs/clusters/tillicum.md`](../../docs/clusters/tillicum.md)), the shared `small-vlm-t214` venv, H200 MIG 1g.18gb slices, one slice per job.

```bash
# from a checkout at `commit`; run.sh checks each checkpoint's sha256 first
R=experiments/2026-11-10-three-pass/run.sh
REPO=$PWD devtools/submit.sh eval --time=02:00:00 $R own fit                          # 443528 (e, t), 443692 (e, t, tt)
REPO=$PWD devtools/submit.sh eval --time=03:00:00 $R own coco two-pass e t            # 443529
REPO=$PWD devtools/submit.sh eval --time=03:00:00 $R own recap two-pass e t           # 443530
REPO=$PWD devtools/submit.sh eval --time=03:00:00 --wrap "$R s coco two-pass e t && $R s recap two-pass e t"  # 443531
REPO=$PWD devtools/submit.sh eval --time=01:30:00 $R own cost two-pass e t ee tt      # 443532
REPO=$PWD devtools/submit.sh eval --time=03:00:00 $R own coco e-ridge t-ridge         # 443586
REPO=$PWD devtools/submit.sh eval --time=03:00:00 $R own recap e-ridge t-ridge        # 443587
REPO=$PWD devtools/submit.sh eval --time=02:00:00 $R own coco tt tt-ridge             # 443693
REPO=$PWD devtools/submit.sh eval --time=02:00:00 $R own recap tt tt-ridge            # 443694
uv run --no-sync python experiments/2026-11-10-three-pass/analyze.py
```

Checkpoints: S-own `/gpfs/scrubbed/jiawei/svlm-twopass-bench/returned/seed/2026-10-31-selfdistill-own-teacher/n-selfdistill-own-s42/checkpoint-22667` (sha256 `b07b2d16…b688`) and S `/gpfs/scrubbed/jiawei/svlm-twopass-bench/returned/seed/2026-10-24-route-selfdistill/n-selfdistill-s42/checkpoint-22667` (sha256 `8725ac78…a640`), both checked by `run.sh`.
Every job ran at `d11d5978` except the second fit (443692), which ran at `761b8d52`, whose only change adds `--schedule tt` to `run.sh`'s fit; that fit reproduced the first fit's `e.pt` and `t.pt` byte for byte (sha256 `2bfc6c4a…2db` and `bbc789de…2b6`), so the ridge scorings of 443586-443587 read the same maps as `results/own/maps.json` describes.
Smoke: the unit tests (`tests/test_extra_passes.py` and `tests/test_two_pass_split.py`, 54 passed, job 443503), basedpyright and codespell on the changed files (443511), and job 443510, which fitted the maps on 5 images per partition and scored every S-own condition on 20 COCO pairs and three on 2 ReCap pairs, where two-pass already matched the committed rows exactly; its cost step failed on a variable-name clash in `inference_cost.py`, fixed in `d11d5978`.

## Expected outputs

- Per model and condition, `results/<own|s>/<condition>/coco1000.json.gz` (the scorer's `coco1000.json`, gzipped) and `results/<own|s>/<condition>/recap256.jsonl` with its header.
- `results/own/maps.json`: the fit's row counts, ridge selection and R² of every map on every partition; the maps themselves (`<schedule>.pt`, 4 MB each) stay at `<output_root>/own/maps/`.
- `results/own/cost/inference-cost.json`: parameters, prefill FLOPs and wall times of two-pass, E2, T3 and their 4-pass versions, measured in one job.
- `results/analysis.json`: every COCO and ReCap number below, written by `analyze.py`.

## Evaluation plan

The anchor must hold first: each model's two-pass row reproduces its committed scoring row by row.
A condition improves on two passes when its paired interval against two-pass excludes zero in the better direction on content NLL; its size is judged in shares of G, with image dependence and ReCap checking that a COCO gain is image-specific.
ImageNet-100 and SugarCrepe run only for a condition that improves on COCO.

## Results

No extra pass helps: every three- and four-pass condition is worse than two passes on S-own and S, on every metric whose interval excludes zero.
The closest is T3 ridge, an image-only text-weight pass whose output a fitted linear map takes back into the first pass's row space, at +0.0133 [+0.0071, +0.0194] nats of COCO content NLL (0.039 of G lost).
Without the map, T3 loses 0.481 of G on S-own and 0.726 on S, and E2, which re-encodes on the image weights, removes nearly all image dependence (0.013 against 1.139 on S-own).
A fourth pass is worse than the third with or without its map.

### Anchor

Each model's two-pass row reproduces the committed scoring exactly: the largest per-image difference over every NLL field the two files share is 0.0 for S-own against `experiments/2026-11-09-c1-twopass-split/results/reference/n-selfdistill-own-s42-twopass.coco1000.json.gz` (12 fields) and for S against `experiments/2026-11-06-twopass-benchmarks/results/n-selfdistill-s42-twopass/coco1000.json.gz` (6 fields, as that file predates the content fields), and 0.0 for both against their SMA-64 `recap256.jsonl` (`results/analysis.json`, `models.<own|s>.anchor`).

### S-own COCO-1000

Values are nats per token; shares of G with 95% intervals; source `results/analysis.json` (`models.own.coco.metrics`).
G is 0.340 [0.311, 0.371] on content NLL, 0.297 [0.267, 0.328] on caption NLL and 0.408 [0.375, 0.442] on image dependence.

| Condition | Content NLL | Share of G              | Caption NLL | Share of G              | Image dependence | Share of G              |
| --------- | ----------- | ----------------------- | ----------- | ----------------------- | ---------------- | ----------------------- |
| N-dist    | 4.6743      | 0                       | 4.8627      | 0                       | 0.8175           | 0                       |
| X-dist    | 4.3339      | 1                       | 4.5656      | 1                       | 1.2258           | 1                       |
| two-pass  | 4.4223      | +0.740 [+0.701, +0.779] | 4.6587      | +0.687 [+0.642, +0.730] | 1.1391           | +0.788 [+0.746, +0.832] |
| E2 raw    | 5.7669      | −3.210 [−3.607, −2.866] | 5.7424      | −2.961 [−3.398, −2.589] | 0.0134           | −1.969 [−2.192, −1.776] |
| E2 ridge  | 4.7367      | −0.183 [−0.290, −0.086] | 4.9043      | −0.140 [−0.261, −0.036] | 0.4365           | −0.933 [−1.073, −0.811] |
| T3 raw    | 4.5861      | +0.259 [+0.146, +0.365] | 4.7009      | +0.545 [+0.435, +0.649] | 0.5932           | −0.549 [−0.664, −0.448] |
| T3 ridge  | 4.4356      | +0.701 [+0.660, +0.743] | 4.6686      | +0.653 [+0.606, +0.699] | 1.1305           | +0.766 [+0.721, +0.813] |
| T4 raw    | 5.3068      | −1.858 [−2.168, −1.584] | 5.3476      | −1.632 [−1.964, −1.346] | 0.4629           | −0.868 [−1.055, −0.698] |
| T4 ridge  | 4.5008      | +0.510 [+0.454, +0.562] | 4.7097      | +0.515 [+0.455, +0.570] | 0.9801           | +0.398 [+0.341, +0.455] |

### S-own ReCap-256

Values are nats per token, source `results/analysis.json` (`models.own.recap.metrics`); G on ReCap NLL is only 0.030 [0.027, 0.033], so the shares there run to double digits and are left in `analysis.json`.

| Condition | ReCap NLL | ReCap dependence |
| --------- | --------- | ---------------- |
| N-dist    | 1.3944    | 0.2512           |
| X-dist    | 1.3642    | 0.3029           |
| two-pass  | 1.3768    | 0.2618           |
| E2 raw    | 1.6015    | 0.0061           |
| E2 ridge  | 1.4922    | 0.0852           |
| T3 raw    | 1.5191    | 0.0974           |
| T3 ridge  | 1.3860    | 0.2466           |
| T4 raw    | 1.8626    | 0.1071           |
| T4 ridge  | 1.4223    | 0.1910           |

### S-own contrasts against two-pass

Paired differences X − two-pass in nats with 95% intervals (negative NLL and positive dependence favor X), and for COCO content the share of G gained (negative means lost); source `results/analysis.json` (`models.own.coco.vs_two_pass`, `models.own.recap.vs_two_pass`).

| Contrast            | Content NLL                | Share of G gained       | Caption NLL                | Image dependence           | ReCap NLL                  | ReCap dependence           |
| ------------------- | -------------------------- | ----------------------- | -------------------------- | -------------------------- | -------------------------- | -------------------------- |
| E2 raw − two-pass   | +1.3447 [+1.3009, +1.3873] | −3.950 [−4.344, −3.609] | +1.0838 [+1.0453, +1.1212] | −1.1257 [−1.1731, −1.0779] | +0.2247 [+0.2144, +0.2351] | −0.2557 [−0.2681, −0.2438] |
| E2 ridge − two-pass | +0.3144 [+0.2904, +0.3377] | −0.924 [−1.025, −0.831] | +0.2456 [+0.2233, +0.2675] | −0.7026 [−0.7388, −0.6659] | +0.1154 [+0.1100, +0.1211] | −0.1766 [−0.1851, −0.1685] |
| T3 raw − two-pass   | +0.1638 [+0.1306, +0.1973] | −0.481 [−0.593, −0.378] | +0.0422 [+0.0115, +0.0735] | −0.5459 [−0.5818, −0.5102] | +0.1423 [+0.1329, +0.1534] | −0.1644 [−0.1800, −0.1480] |
| T3 ridge − two-pass | +0.0133 [+0.0071, +0.0194] | −0.039 [−0.057, −0.021] | +0.0099 [+0.0040, +0.0157] | −0.0086 [−0.0177, +0.0002] | +0.0091 [+0.0083, +0.0101] | −0.0153 [−0.0168, −0.0137] |
| T4 raw − two-pass   | +0.8846 [+0.8318, +0.9387] | −2.598 [−2.907, −2.328] | +0.6889 [+0.6408, +0.7388] | −0.6762 [−0.7404, −0.6139] | +0.4858 [+0.4386, +0.5364] | −0.1548 [−0.2221, −0.0866] |
| T4 ridge − two-pass | +0.0785 [+0.0649, +0.0924] | −0.231 [−0.274, −0.190] | +0.0510 [+0.0385, +0.0638] | −0.1590 [−0.1783, −0.1399] | +0.0455 [+0.0427, +0.0485] | −0.0709 [−0.0748, −0.0669] |

### S (raw conditions)

Source `results/analysis.json` (`models.s`); the G endpoints are the same N-dist and X-dist rows as above.

| Condition | Content NLL | Share of G              | Caption NLL | Image dependence | ReCap NLL | ReCap dependence |
| --------- | ----------- | ----------------------- | ----------- | ---------------- | --------- | ---------------- |
| two-pass  | 4.4224      | +0.740 [+0.701, +0.779] | 4.6567      | 1.1289           | 1.3775    | 0.2600           |
| E2 raw    | 5.6382      | −2.831 [−3.198, −2.513] | 5.5781      | 0.0279           | 1.6162    | 0.0029           |
| T3 raw    | 4.6696      | +0.014 [−0.117, +0.135] | 4.7661      | 0.6443           | 1.5594    | 0.0837           |

| Contrast          | Content NLL                | Share of G gained       | Caption NLL                | Image dependence           | ReCap NLL                  | ReCap dependence           |
| ----------------- | -------------------------- | ----------------------- | -------------------------- | -------------------------- | -------------------------- | -------------------------- |
| E2 raw − two-pass | +1.2158 [+1.1709, +1.2599] | −3.572 [−3.936, −3.257] | +0.9214 [+0.8830, +0.9584] | −1.1010 [−1.1491, −1.0530] | +0.2387 [+0.2204, +0.2605] | −0.2571 [−0.2825, −0.2335] |
| T3 raw − two-pass | +0.2472 [+0.2117, +0.2834] | −0.726 [−0.855, −0.609] | +0.1094 [+0.0758, +0.1427] | −0.4846 [−0.5215, −0.4478] | +0.1819 [+0.1699, +0.1952] | −0.1763 [−0.1959, −0.1553] |

### How far each extra pass moves the rows

R² of the rows the splice would read against pass 1's final rows, on the 1,000 held-out ImageNet-100 validation images (250,307 rows); "rescaled" is the raw rows at the target's RMS, what the raw conditions hand the splice up to the connector, and "ridge" is the fitted map; source `results/own/maps.json` (`schedules.<e|t|tt>.r2.val`).

| Extra passes | Rescaled R² | Ridge R² | Ridge penalty (× mean Gram diagonal) |
| ------------ | ----------- | -------- | ------------------------------------ |
| e            | −0.792      | 0.291    | 1e-3                                 |
| t            | −0.906      | 0.733    | 1e-6                                 |
| tt           | −1.227      | 0.534    | 1e-4                                 |

Fit and selection R² are within 0.025 of the held-out values for every map, so none is overfitted (`results/own/maps.json`).

### Cost of an extra pass

S-own, the first 100 COCO-1000 images after 5 warmup images, bf16, math SDPA, one H200 MIG 1g.18gb slice, every arm in job 443532; minimal FLOPs are for the first image's 247 image rows; source `results/own/cost/inference-cost.json` (`arms.<cond>`).

| Arm      | Passes | Minimal image-row FLOPs (G) | Added per extra pass (G) | Measured prefill FLOPs without head (G) | Median prefill (ms) | Median scoring forward (ms) | Median decode step (ms) |
| -------- | ------ | --------------------------- | ------------------------ | --------------------------------------- | ------------------- | --------------------------- | ----------------------- |
| two-pass | 2      | 457.6                       |                          | 551.6                                   | 61.0                | 65.3                        | 18.6                    |
| E2       | 3      | 689.1                       | 231.6 (an encoding)      | 870.1                                   | 91.6                | 99.6                        | 18.5                    |
| T3       | 3      | 683.2                       | 225.6 (a reading)        | 784.1                                   | 88.3                | 96.3                        | 18.6                    |
| E3       | 4      | 920.7                       | 231.6 each               | 1188.7                                  | 121.2               | 132.7                       | 18.6                    |
| T4       | 4      | 908.8                       | 225.6 each               | 1016.7                                  | 114.7               | 125.8                       | 18.5                    |

Each extra pass adds about half of the two-pass path's image-row FLOPs (+50.6% for an encoding, +49.3% for a reading) and 27-31 ms of prefill per image on a MIG slice; decode steps are unchanged, since they read the cache the reading pass fills.
The measured counts run above the minimal ones for e passes because a routed visual-expert projection also runs its unused text sibling (`devtools/inference_cost.py`, its docstring); E3, the 4-pass E2, was timed but not scored.

### Readings

1. **An untrained extra pass does not help, so two passes is where this schedule stops paying.**
    No condition beats two-pass on any metric with an interval that excludes zero, on either model; firstmate's prior holds.
    The reading pass was trained on one kind of input, the first pass's final rows after the splice, and every extra pass moves the rows away from it: their R² against the first pass's rows is −0.79 to −1.23 before any map, so at the right RMS they are further from the target than its mean is.
1. **Re-encoding on the image weights destroys the image.**
    E2 gives the image-specific weights their own output, which they never saw as input (they were trained on stem patches), and the result carries almost nothing image-specific: COCO image dependence falls from 1.139 to 0.013 on S-own and from 1.129 to 0.028 on S, ReCap dependence to 0.006 and 0.003.
    Even the best linear map back explains only 0.291 of the first pass's rows, and E2 ridge still loses 0.924 of G with image dependence at 0.437, so the second encoding has thrown away most of what the reader uses, not just re-coded it; this matches C1's C, where the image weights on the first pass's rows also broke reading.
1. **A second text-weight pass keeps the image but re-codes it, and the reader cannot read the new code.**
    T3's rows are the reading pass's own final image rows, so T3 is the literal "run the model over itself again".
    Raw, they lose 0.481 of G on S-own and 0.726 on S, and roughly halve the image dependence (0.593 and 0.644 against 1.139 and 1.129), the same failure as C1's B0, where rows from another stage of the network collapsed the reader.
    A linear map recovers 0.733 of the first pass's rows from them, and T3 ridge comes back to within 0.013 [0.007, 0.019] nats of two-pass with image dependence unchanged (−0.009 [−0.018, +0.000]), so the second text pass keeps most of the image in linearly recoverable form; the remaining gap is what the 27% the map cannot recover costs, and nothing the extra pass adds shows up as a gain.
1. **A fourth pass compounds the drift.**
    T4 raw is far worse than T3 raw (content +0.885 against +0.164 nats over two-pass, ReCap NLL 1.863 against 1.519), and its map recovers less (R² 0.534 against 0.733), so T4 ridge loses 0.231 of G against T3 ridge's 0.039.
    Iterating the reading pass does not converge to a fixed point the reader can use; each pass moves the image rows further from what it was trained to read.
1. **The two models agree.**
    S, trained without its own teacher norms and connector, fails in the same two ways (E2 dependence 0.028, T3 raw +0.247 nats), and its T3 loss is larger than S-own's (0.726 against 0.481 of G), so the teacher parameters are not what makes the extra passes fail.

For the paper this answers "why two passes": at inference, a third pass over the same weights, by either route, moves the image rows off the distribution the reading pass was trained on and costs about 50% more image compute; together with S's null result for a better external encoding (+0.004 nats, thesis-evidence report, section 4), the two-pass gain comes from training the reader on its own first pass, and a deeper recursive schedule would have to be trained, not just run longer.

### Caveats

- Every condition is an inference-time change to models trained with exactly two passes; none says what a model trained with three passes would reach.
- The ridge maps were fitted on ImageNet-100 images read with "A photo" and applied to COCO and ReCap captions; an in-domain map might narrow T3 ridge's last 0.013 nats, but it maps back toward the first pass's rows, so at best it would recover two-pass, not beat it.
- S was run raw only; its ridge and 4-pass conditions, ImageNet-100 top-1 and SugarCrepe were not run (the last two only run for a condition that beats two-pass).
- Wall times are from one MIG slice in one job and compare only with each other.

## Log

- 2026-11-09: the captain asked whether the two-pass model can run over itself three times; firstmate wrote the spec (E2 and T3, raw and ridge-mapped, S-own and S if cheap, optional 4-pass).
- 2026-11-09: `--extra-passes` and unit tests (443503, 54 passed), lint (443511), smoke (443510) at `20a45891`; the smoke's cost step failed on a name clash, fixed in `d11d5978`.
- 2026-11-09: maps, raw and ridge scoring, S raw scoring and the cost job (443528-443532, 443586-443587) at `d11d5978`; no three-pass condition beat two-pass, so ImageNet-100 and SugarCrepe were skipped and the 4-pass version was run for T, the better variant (443692-443694, the fit at `761b8d52`); 3.16 MIG slice-hours in all, above the spec's 1-2 because S and the 4-pass runs were added.
