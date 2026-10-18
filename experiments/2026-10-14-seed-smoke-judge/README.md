---
id: 2026-10-14-seed-smoke-judge
title: "[P0-X] Smoke 6: the evaluation path on the seed cluster, tier A in one command and three CAPEval judge passes"
# proposed -> approved -> running -> results -> done, or abandoned (docs/experiment-workflow.md)
status: results
owner: firstmate (svlm-seed-smoke)
# The agent that launches it once approved. The runner:<name> label on the Linear issue wins over this field; empty means tillicum, the captain's own agent (docs/experiment-workflow.md#runners).
runner: seed
question: Does the campaign's evaluation path work from the seed cluster, with the tier-A command finishing every measurement of a checkpoint and the CAPEval judge finishing three passes of a fixed caption set through Tillicum's judge model, and how far do judge passes differ from each other and from Tillicum's?
pr: https://github.com/leo1oel/small-vlm/pull/45
# Linear issue (e.g. SMA-12) where the captain discusses and approves; `new --from-linear`, `new --create-linear` or `link` fills it.
linear: SMA-52
# Becomes exp/sma-12-YYYY-MM-DD-slug when linked, so Linear's GitHub integration links the PR.
branch: exp/sma-52-2026-10-14-seed-smoke-judge
# Full SHA the jobs run, recorded at approval. Later commits may only touch experiments/.
commit: 3a9d8380b92228c7ff02c8e0c9fac639c8b44234
config: none (evaluation only)
launcher: devtools/eval_capeval_judge.slurm (PASSES=3) on results/tillicum-default-levers/capeval-captions.json; LIMIT=100 devtools/eval_tier_a.sh on Smoke 1's checkpoint-300
# The cluster profile the jobs run on (docs/clusters/<name>.md); required once launched.
cluster: merlin
# Absolute path on the runner's cluster, normally $VLM_RUNS_ROOT/<id>.
output_root: /mnt/bn/tiktok-mm-5/aiic/users/liushuai/small-vlm-seed/runs/2026-10-14-seed-smoke-judge-a01
gpu_budget: 2 tier-A GPU jobs x 1 GPU x under 90 min (about 2 GPU-hours at most); judge and summary jobs without GPU, 6 x 5,169-item judge passes in all
# The Slurm jobs (or, off Slurm, launch ids) whose completion finishes the run; move superseded jobs to the Log.
jobs:
  - {id: "2733417ed7e3e2c4", arm: judge-check, kind: judge}
  - {id: "6176fe5d0dc87d06", arm: fixed-captions, kind: judge}
  - {id: "03059573ba9a2c9a", arm: tier-a, kind: eval}
  - {id: "d3bcf6bb20edc3e3", arm: tier-a, kind: eval}
  - {id: "87b43f03b9cc5519", arm: tier-a, kind: judge}
  - {id: "278a3bd30c62b0d6", arm: tier-a, kind: eval}
#  - {id: 123456, arm: baseline, kind: train}
result: "PASS: all 3 criteria; fixed C spread 3.1341 flagged; tier-A C 25.9173 [20.3952,32.2081], P 6.1088 [4.2357,8.5029]; COCO NLL delta 0.0."
# Checkpoints the runner uploads to Azure for later analysis (devtools/checkpoint_return.py): always the final one of every run, plus these steps; optimizer: true adds optimizer and resume state.
return_checkpoints: {steps: [], optimizer: false}
# W&B (project small-vlm, group = id; runs are named <id>/<arm>): `experiments.py wandb <id>` and `sync` fill runs with each arm's run URL; report is an optional W&B report URL.
wandb:
  runs: {}
  report:
---

# [P0-X] Smoke 6: the evaluation path on the seed cluster, tier A in one command and three CAPEval judge passes

Smoke 6 of 6 for runner `seed`; run it last, because its tier-A arm evaluates Smoke 1's checkpoint.
Follow [docs/onboarding-external-agent.md](../../docs/onboarding-external-agent.md) for every step; this spec says what runs and what counts as passing.

## Question and hypothesis

Every campaign checkpoint is evaluated with one command, `devtools/eval_tier_a.sh` ([docs/evaluation-harnesses.md](../../docs/evaluation-harnesses.md#tier-a)): COCO-1000 and ReCap-256 scores on one GPU, CAPEval captions at 2048 tokens on another, three judge passes, and a summary with intervals.
On the seed cluster that command has never run, and the judge, an Azure OpenAI deployment called once per image, must reach the endpoint from the cluster's nodes, finish every item under rate limits, and use the same model as Tillicum's.
The judge is not deterministic, and the campaign's statistics fold its pass-to-pass noise into every CAPEval interval, so this smoke also judges one fixed caption set three times and compares the passes with each other and with Tillicum's pass on the same captions; that spread is a first measurement for SMA-12 (P0.2 re-judge).

## Design

| Arm            | Input                                                                                                     | What runs                                                                                 |
| -------------- | --------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------- |
| fixed-captions | [`results/tillicum-default-levers/capeval-captions.json`](results/tillicum-default-levers/), 100 captions | one judge job, `PASSES=3` (the launcher's default), into `pass-1` to `pass-3`             |
| tier-a         | Smoke 1's `checkpoint-300` on this cluster                                                                | `LIMIT=100 devtools/eval_tier_a.sh`: scores, captions, three judge passes and the summary |

The fixed captions are the 100 CAPEval captions of Tillicum's step-300 default-levers checkpoint (docs/training-throughput.md, Validation), 5,169 checklist items, judged once on Tillicum on 2026-10-10 by `gpt-5.4-2026-03-05` at C 24.03, P 6.12 (yes 76, no 1,166).
That evaluation directory was brought in with `experiments.py collect`, so the captions, Tillicum's per-item verdicts (`judge/evaluate.jsonl.gz`) and its metrics travel with this spec, recorded with their sha256 in `collected.json`.
`LIMIT=100` runs every tier-A measurement on its first 100 items (COCO-1000 pairs, ReCap-256 samples, CAPEval images), which exercises every job of the command at about a third of a full evaluation's cost.

The proposal's statement that ReCap-256 was not on Azure is superseded by the Smoke 1 setup: current-main `fetch_azure_assets.py` at `61b51460eb2b46eb62b53c34e41e7900539db9f7` fetched it successfully, and `$VLM_BENCHMARKS/evalset-recap256` is already present ([setup asset receipt](https://github.com/leo1oel/small-vlm/blob/d17b8bd4674883962ff4a33cfc56191e8cc50d52/experiments/2026-10-14-seed-onboarding-smoke/setup/evidence/assets-fetch-receipt.json)). Use that original benchmark set; no Smoke 3 rebuild is needed.
The approved missing-set outcome remains unchanged if the set is unavailable when this run executes: the `scores` job writes `coco1000.json` and fails at ReCap-256, the other jobs and the summary still run, and the Results report the missing set, which the campaign must resolve before tier A runs on this cluster.

## Run

Environment: the cluster profile from Smoke 1 (bring it onto this branch as runbook step 5 says; the approval covers it, see Smoke 1's Run section) and the same venv.
The judge runs on the nodes of the profile's `api` shape; when Smoke 1 found `azure-openai-egress` unreachable there, run it with the shape that reaches the endpoint and say which in the Log.

Before launch (runbook step 10), a five-image, one-pass judge run: `CAPTIONS=$PWD/experiments/$ID/results/tillicum-default-levers/capeval-captions.json MODEL_NAME=$ID-smoke OUTPUT_DIR=$VLM_RUNS_ROOT/$ID-a01/judge-check LIMIT=5 PASSES=1 devtools/submit.sh api --time=00:15:00 devtools/eval_capeval_judge.slurm`.

After approval, from the launch checkout (runbook step 11):

```bash
ID=2026-10-14-seed-smoke-judge; ROOT=$VLM_RUNS_ROOT/$ID-a01; export VLM_LOG_DIR=$ROOT/logs
FIXED=$(CAPTIONS=$PWD/experiments/$ID/results/tillicum-default-levers/capeval-captions.json MODEL_NAME=$ID-fixed-captions \
  OUTPUT_DIR=$ROOT/fixed-captions LIMIT=100 PASSES=3 devtools/submit.sh api --parsable --time=01:30:00 devtools/eval_capeval_judge.slurm)
echo "  - {id: $FIXED, arm: fixed-captions, kind: judge}"
CKPT=$VLM_RUNS_ROOT/2026-10-14-seed-onboarding-smoke-a02/control/fp32/full/checkpoint-300   # Smoke 1's actual a02 run
LIMIT=100 devtools/eval_tier_a.sh "$CKPT" "$ROOT/tier-a" --name $ID-tier-a --time=01:30:00
```

`eval_tier_a.sh` prints one `jobs:` line per job (scores, captions, judge, summary); add `arm: tier-a` to each.
Once all jobs ended, from the experiment checkout:

```bash
uv run --no-sync python devtools/experiments.py collect $ID fixed-captions $ROOT/fixed-captions
uv run --no-sync python devtools/experiments.py collect $ID tier-a $ROOT/tier-a
uv run --no-sync python - experiments/$ID/results/tillicum-default-levers/judge \
  $ROOT/fixed-captions/pass-1 $ROOT/fixed-captions/pass-2 $ROOT/fixed-captions/pass-3 <<'EOF' \
  | tee experiments/$ID/results/fixed-captions/agreement.json
import gzip, itertools, json, sys
from pathlib import Path
ref, passes = sys.argv[1], sys.argv[2:]
CODES = {"yes": "y", "no": "n", "not_mentioned": "m"}
def read_lines(path):
    if path.is_file():
        return path.read_text().splitlines()
    return gzip.open(f"{path}.gz", "rt").read().splitlines()
def load(d):
    d = Path(d)
    if (d / "verdicts.jsonl").is_file() or (d / "verdicts.jsonl.gz").is_file():
        rows = [json.loads(line) for line in read_lines(d / "verdicts.jsonl")]
        verdicts = {(r["image_id"], i): c for r in rows for i, c in enumerate(r["verdicts"])}
    else:
        rows = [json.loads(line) for line in read_lines(d / "evaluate.jsonl")]
        verdicts = {(r["image_id"], v["item_index"]): CODES[v["verdict"]] for r in rows for v in r.get("gt_verdicts") or []}
    summary = next(iter(json.loads((d / "metrics.json").read_text())["models"].values()))["summary"]
    model = json.loads((d / "judge_metadata.json").read_text()).get("response_models")
    return {"images": len(rows), "failed": sum(r.get("status") != "ok" for r in rows), "items": len(verdicts),
            "C": summary["C"], "P": summary["P"], "model": model, "verdicts": verdicts}
runs = {"tillicum": load(ref)} | {f"pass{i + 1}": load(d) for i, d in enumerate(passes)}
def agree(a, b):
    keys = set(a) & set(b)
    return sum(a[k] == b[k] for k in keys) / len(keys) if keys else 0.0
print(json.dumps({
    "runs": {k: {x: v[x] for x in ("images", "failed", "items", "C", "P", "model")} for k, v in runs.items()},
    "verdict_agreement": {f"{a} vs {b}": round(agree(runs[a]["verdicts"], runs[b]["verdicts"]), 4)
                          for a, b in itertools.combinations(runs, 2)},
}, indent=2))
EOF
```

There is no checkpoint to return.

Smoke check before approval (job id and what it showed):

Native Merlin preparation: [native contract](setup/native-smoke6.md). The actual pre-launch submission is recorded below.
Six invocation manifests preserve the five-image/one-pass check, fixed 100-caption/three-pass arm,
two separate single-GPU tier-A jobs (100 items, 2048-token MATH captions), three-pass tier-A judge,
and CPU summary. Actual Smoke 1 setup evidence gates the judge check; the tier-A arm additionally
requires its real checkpoint-300 and first-100 COCO baseline. Preparation alone does not satisfy those gates.
The copied cluster profile/page are the runbook's allowed setup addition; approved core is unchanged.
The native output root is the absolute `output_root:` above (`$VLM_RUNS_ROOT/$ID-a01`),
including `judge-check/`; its checkpoint input and first-100 COCO baseline come from
Smoke 1's `2026-10-14-seed-onboarding-smoke-a02` run. The commands above retain the
original scheduler form with those actual paths; Merlin uses the six native invocations
documented in the linked contract.

The five-image, one-pass CPU judge check was submitted at **2026-10-15 17:30:05 UTC** as **`2733417ed7e3e2c4`**, attempt `smoke6-judge-check-a01`, from immutable `4b3bd2775088da3b52d9a2690f60ba07f8a36655` (recorded head `3a9d8380b92228c7ff02c8e0c9fac639c8b44234`, approved core `b32c74ada2524b2a9137c7efd64d181832b4131f`). Shape: **0 GPUs / 1 worker / 2 CPUs / 8192 MiB, 15 minutes**, original `LIMIT=5 PASSES=1`; output is `<output_root>/judge-check`. [Actual prelaunch gate](setup/evidence/prelaunch-gate.json), [submission](setup/evidence/smoke6-judge-check-a01/submission.json), [native snapshot at 17:36:27 UTC: running](setup/evidence/smoke6-judge-check-a01/platform-20261015T173627Z.json). The snapshot confirms the native lifecycle only; no judge completion or Smoke 6 pass is claimed. The later passed completion and main-arm submissions are recorded below.

The precheck **passed at 2026-10-15 17:38:34 UTC**, original child exit 0: **5 images / 208 items**, response model **`gpt-5.4-2026-03-05`**, C 12.5 and P 3.8462 ([completion](setup/evidence/smoke6-judge-check-a01/completion.json), [result](setup/evidence/smoke6-judge-check-a01/result.json)). These five-image figures are technical precheck results, not the final fixed-caption arm.

After its actual passed evidence was validated, the existing controller submitted the following exact modes from immutable `4b3bd2775088da3b52d9a2690f60ba07f8a36655`:

| Mode           | Native job         | Submitted UTC | Original shape / protocol                                              |
| -------------- | ------------------ | ------------- | ---------------------------------------------------------------------- |
| fixed-captions | `6176fe5d0dc87d06` | 17:40:35      | 0 GPUs, 2 CPUs, 8192 MiB, 90 min; 100 fixed captions, 3 judge passes   |
| scores         | `03059573ba9a2c9a` | 17:40:51      | 1 H100, 1 CPU, 30720 MiB, 90 min; first100 COCO and ReCap              |
| captions       | `d3bcf6bb20edc3e3` | 17:41:08      | 1 H100, 1 CPU, 30720 MiB, 90 min; 100 images, 2048-token MATH captions |

[Fixed-caption submission](setup/evidence/smoke6-fixed-captions-a01/submission.json), [scores submission](setup/evidence/smoke6-scores-a01/submission.json), [captions submission](setup/evidence/smoke6-captions-a01/submission.json). Each had a real predecessor gate before allocation; no GPU job waits for a predecessor. Submission does not establish execution or completion. The generated-caption judge was subsequently submitted after actual caption completion, as recorded below. Summary was subsequently submitted after all actual predecessors passed, as recorded in the Log.

## Expected outputs

- `$ROOT/fixed-captions/pass-{1,2,3}/`, collected into `results/fixed-captions/` (each pass's `verdicts.jsonl`, metrics and metadata), and `results/fixed-captions/agreement.json`: images, failed images, items, C, P and the response model of each pass and of Tillicum's, and the share of checklist items with the same verdict for every pair.
- `$ROOT/tier-a/` with `coco1000.json`, `recap256.jsonl`, `capeval-captions.json`, `capeval-caption-stats.json`, `judge/pass-{1,2,3}/`, `timings-*.tsv` and `tier_a.json`, collected into `results/tier-a/`.
- Logs under `$ROOT/logs/`.

## Evaluation plan

The smoke passes when every one of these holds:

1. **Judge:** the fixed-captions job finished three passes, each with 100 images, no failed image and 5,169 judged items, and every pass's `judge_metadata.json` names Tillicum's response model (`gpt-5.4-2026-03-05`); another model fails the smoke, since it makes every seed CAPEval number incomparable.
1. **Tier A:** every job `eval_tier_a.sh` submitted completed, `tier_a.json` holds every measurement with its interval, and the `timings-*.tsv` files give each measurement's wall time; the only accepted failure is ReCap-256 missing on this cluster, reported as above.
1. **Consistency:** tier A's COCO-1000 caption-token NLL on the first 100 pairs equals Smoke 1's on the same checkpoint (`results/control/coco1000.json` on Smoke 1's branch) within 0.01, since both run the same scorer.

The numbers it reports beyond that are measurements, not pass criteria: the spread of C and P across the fixed-caption passes, each pass minus Tillicum's (C 24.03, P 6.12), the per-item verdict agreement, and tier A's CAPEval at 2048 tokens with its interval.
A pass-to-pass C spread above 3 points is flagged on the PR, because the campaign's decision rules treat a few points of C as judge noise.

## Results

**PASS — all three evaluation criteria are satisfied.** Final summary completed **2026-10-15 19:21:18 UTC**; original collection and agreement calculation completed **19:22:21 UTC**. These are the prescribed first-100 smoke measurements, not a full campaign evaluation.

1. **Judge: PASS.** The fixed-caption arm completed exactly three passes, each with **100 images / 5,169 checklist items / zero failed images**. All actual response models are **`gpt-5.4-2026-03-05`**, matching Tillicum. [Agreement and counts](results/fixed-captions/agreement.json), [completion](setup/evidence/smoke6-fixed-captions-a01/completion.json).
1. **Tier A: PASS.** Scores, 2048-token MATH captions, three generated-caption judge passes, and summary all completed with exit 0. COCO, ReCap and CAPEval measurements and their intervals are present in [tier_a.json](results/tier-a/tier_a.json); ReCap was available, so no missing-set exception was used. [Summary completion](setup/evidence/smoke6-summary-a01/completion.json), [summary result](setup/evidence/smoke6-summary-a01/result.json). Original GPU timings and separately derived judge timings are reported below; no measurement was rerun to obtain them.
1. **Consistency: PASS.** Correct-image COCO **caption-token NLL = 4.724852272933934**, identical to Smoke 1 on the same checkpoint and first 100 ordered pairs: **absolute difference 0.0 \<= 0.01**. The entire `coco1000.json` is byte-identical, SHA256 `21342a5c273601164f1fc42b53f4f6f30994824157e48aac75c476b4e86d2d3d`. This is the EOS-excluded primary metric; the separate EOS-inclusive value is 5.41260267386041. [Scores evidence](setup/evidence/smoke6-scores-a01/result.json).

### Fixed-caption judge variation

Deltas below use Tillicum's full stored values **C 24.0279 / P 6.1192** (the spec rounds these to 24.03 / 6.12). Every row has 100 images, 5169 items, zero failed images and the required response model.

| Fixed captions     |       C |      P | Delta C vs Tillicum | Delta P vs Tillicum |
| ------------------ | ------: | -----: | ------------------: | ------------------: |
| Tillicum reference | 24.0279 | 6.1192 |              0.0000 |              0.0000 |
| Seed pass 1        | 20.9905 | 6.7281 |             -3.0374 |             +0.6089 |
| Seed pass 2        | 23.8344 | 6.0065 |             -0.1935 |             -0.1127 |
| Seed pass 3        | 24.1246 | 6.5758 |             +0.0967 |             +0.4566 |

**Required flag: fixed-caption C range = 3.1341 points (> 3).** P range = 0.7216. This is the prescribed judge-noise flag, not an additional failure criterion. Exactly the original three passes are retained. [Fixed-caption collection manifest](results/fixed-captions/collected.json).

| Verdict comparison | Agreement across 5,169 items |
| ------------------ | ---------------------------: |
| Tillicum vs pass 1 |                       86.79% |
| Tillicum vs pass 2 |                       87.23% |
| Tillicum vs pass 3 |                       88.80% |
| Pass 1 vs pass 2   |                       87.13% |
| Pass 1 vs pass 3   |                       86.67% |
| Pass 2 vs pass 3   |                       88.84% |

These are the original README snippet's calculations, rounded to four decimal places in [agreement.json](results/fixed-captions/agreement.json). They measure variation for one fixed caption set; they do not establish a training-arm difference.

### Tier-A measurements

All measurements use the original Smoke 1 checkpoint-300. COCO and ReCap each contain the first 100 samples; CAPEval contains 100 captions at the original 2048-token cap, greedy MATH SDPA. Intervals are the unchanged `eval_stats.py` bootstrap output. CAPEval uses **10,000 two-level image/pass draws**.

| Measurement                        |     Value | 95% interval          |
| ---------------------------------- | --------: | --------------------- |
| COCO caption-token NLL, correct    |  4.724852 | [4.529219, 4.927376]  |
| COCO shuffled minus correct NLL    | -0.030434 | [-0.102790, 0.033686] |
| COCO blank minus correct NLL       |  0.532218 | [0.417194, 0.640114]  |
| ReCap image NLL                    |  2.251429 | [2.206352, 2.298216]  |
| ReCap shuffled minus image NLL     |  0.003319 | [-0.001356, 0.007902] |
| ReCap text-only minus image NLL    | -0.004294 | [-0.010020, 0.001389] |
| ReCap gray minus image NLL         | -0.001023 | [-0.006735, 0.004515] |
| ReCap text-blocked minus image NLL | -0.004294 | [-0.010020, 0.001389] |
| CAPEval C, mean over three passes  |   25.9173 | [20.3952, 32.2081]    |
| CAPEval P, mean over three passes  |    6.1088 | [4.2357, 8.5029]      |

Generated-caption judge passes have C **27.4521 / 26.0399 / 24.2600**, P **5.8492 / 6.0178 / 6.4593**, each with 100 images / 5169 items / zero failures and the required model. Its C range **3.1921 > 3** is also flagged; P range is 0.6101. Caption statistics: mean **554.85 tokens / 356.84 words**, **10/100 at cap**, **7/100 looping** by the original 12-gram rule. These are measurements, not new rejection thresholds. [Full summary](results/tier-a/tier_a.json), [caption statistics](results/tier-a/capeval-caption-stats.json), [tier-A collection manifest](results/tier-a/collected.json).

### Observed wall times

| Measurement                              |         Seconds | Evidence                                    |
| ---------------------------------------- | --------------: | ------------------------------------------- |
| COCO scores                              |              93 | Original `timings-scores.tsv`               |
| ReCap scores                             |              71 | Original `timings-scores.tsv`               |
| CAPEval caption generation               |            1589 | Original `timings-captions.tsv`             |
| Caption statistics                       |              13 | Original `timings-captions.tsv`             |
| Fixed-caption judge passes 1 / 2 / 3     | 332 / 280 / 339 | Original pass-start/end timestamps; derived |
| Generated-caption judge passes 1 / 2 / 3 | 188 / 383 / 293 | Original pass-start/end timestamps; derived |

The unchanged judge launcher logs timestamps but does not write a timing TSV. [Judge timing evidence](setup/evidence/judge-timings-derived.json) retains those exact lines and verifies each original log against its completion hash. The two clearly named derived files, [fixed-caption timings](results/fixed-captions/timings-judge-derived.tsv) and [tier-A judge timings](results/tier-a/timings-judge-derived.tsv), use adjacent pass-start/end differences at one-second resolution, including per-pass Python startup/output writing and excluding native setup. They are post-run analysis, not original launcher files. [Original score timings](results/tier-a/timings-scores.tsv), [original caption timings](results/tier-a/timings-captions.tsv).

The native adapter preserves each original invocation and resources; it does not claim a Slurm allocation. Final CPU summary job **278a3bd30c62b0d6** is natively finished, exit 0. Original collect retained **27 fixed-caption files and 42 tier-A files**, plus manifests; the unmodified agreement snippet also succeeded. Every transferred file was checked against its stored SHA256, and gzip files were decompressed to verify the collector's original-byte hashes and sizes. [Collection completion](setup/evidence/smoke6-collect-a01/completion.json), [copy verification](setup/evidence/collected-copy-20261015T192309Z.json). There is no checkpoint return or training W&B upload for this evaluation-only PR. Run directories remain available.

## Log

- 2026-10-15 19:23 UTC: original CPU summary completed at 19:21:18, exit 0; native job `278a3bd30c62b0d6` was verified finished at 19:21:33. Completion SHA256 `796875f666736e5092082f998f36bdea9d0979cf72fa0e76e681041bfea6b4a1`; summary `tier_a.json` SHA256 `04182290cc2c4faba09f31aa1c60908abe50dd3292d9c2dda72a366a378f8771`. Verified immutable source/artifact/output hashes, then executed the original two collect commands and exact README agreement snippet once in the separate writable results checkout, all exit 0 at 19:22:21. Original-byte hashes and sizes of all collected files passed readback verification. Added explicitly derived judge timing TSVs from existing timestamp lines; no GPU/API job, judge pass or measurement was rerun. All three criteria pass; both C-spread flags are reported. No checkpoint or W&B upload is applicable.

- 2026-10-15 18:56:05 UTC: generated-caption judge completed all three original passes, exit 0, required response model `gpt-5.4-2026-03-05`, 100 images / 5169 items per pass. C range 3.1921 is reported alongside the fixed-caption range 3.1341; no additional pass is scheduled. Completion SHA256 `e27ec57adaa75ab82ef44de280a8081a373340c9a6d1b829443209b98c5dc4d9`. Invoked the existing `python3 /tmp/small-vlm-smoke6-a01.py submit summary` controller once after all three actual predecessor completions; its read-only evidence/source/output verification passed, and it submitted CPU summary **`278a3bd30c62b0d6`** at **19:07:01 UTC** from the unchanged frozen checkout. Original shape: 0 GPUs / 2 CPUs / 8192 MiB / 1200 seconds. [Submission](setup/evidence/smoke6-summary-a01/submission.json). All six modes are now submitted; do not invoke the controller again. Submission does not establish summary completion.

- 2026-10-15 18:29:54 UTC: captions job `d3bcf6bb20edc3e3` actually passed with **100 captions / 2048-token limit / MATH SDPA**, exit 0. [Completion](setup/evidence/smoke6-captions-a01/completion.json) SHA256 `07230c89e0b850b7eb459683ce9342640c75bf59f8b078acc6b551d9f10117a7`; [result and output hashes](setup/evidence/smoke6-captions-a01/result.json). The previously reviewed controller validated the actual source, completion and artifact evidence, then executed `python3 /tmp/small-vlm-smoke6-a01.py submit judge` once. Actual native judge job **`87b43f03b9cc5519`**, original **0 GPU / 2 CPU / 8192 MiB / 4-hour** shape, 100 images and three passes, immutable HEAD `4b3bd2775088da3b52d9a2690f60ba07f8a36655`; [submission](setup/evidence/smoke6-judge-a01/submission.json). Summary remains unsubmitted. This evaluation uses the existing checkpoint and does not depend on the operator's later training-corpus HDFS migration.

- 2026-10-15 18:06 UTC: verified fixed-caption and scores completion, all frozen source hashes, completion artifacts and output hashes. Fixed captions finished 18:04:29 with three complete 100-image/5169-item/zero-failure passes; C 20.9905/23.8344/24.1246, P 6.7281/6.0065/6.5758. Reported C spread 3.1341 > 3 as required; no extra pass or retry. Scores finished 17:59:14, COCO byte-identical to Smoke 1 (caption-NLL delta 0.0), ReCap 100 rows complete. Their exact public receipts are archived in the experiment. Captions were 31/100 at 18:05 with no original-log error lines; no caption completion, generated-caption judge, summary or overall pass is claimed.

- 2026-10-15 17:41:08 UTC: the five-image check completed at **17:38:34 UTC**, exit 0, using the required actual response model. Completion SHA256 `3adbc4f1069b722dc90d8093e4ed5ee33e1687a05ed441c7dedd1f8a17af5158`; result SHA256 `a181b8cbddaa1352c9e392a773f48d31239e1dd37ad9978d63d04f35581ea960`. Executed the already-reviewed controller once per mode: `python3 /tmp/small-vlm-smoke6-a01.py submit fixed-captions`, then `submit scores`, then `submit captions`. Actual native jobs are `6176fe5d0dc87d06`, `03059573ba9a2c9a` and `d3bcf6bb20edc3e3`. The original resources, pass counts, token limits and frozen source were unchanged. [Exact public receipt-copy inventory](setup/evidence/receipt-copy-20261015T1741Z.json). The root gate and judge-check were not rerun. Final generated-caption judge, summary, collection, agreement calculation and Smoke 6 acceptance remain pending.

- 2026-10-14: proposed by firstmate (svlm-seed-smoke) as Smoke 6 of the seed onboarding series; Tillicum's evaluation of the step-300 default-levers checkpoint collected into `results/tillicum-default-levers/`, and the agreement snippet checked on it (agreement 1.0 against itself, and against a `verdicts.jsonl` written from it by `eval_capeval_judge.py`'s writer).

- 2026-10-14: rebased onto `main` at `6b8e06b` before approval, to use the one-command tier-A evaluation and the three-pass judge launcher.

- 2026-10-16: prepared native Merlin adapters only. Added the missing `LIMIT=100` to the fixed-caption Run command: the approved Design requires 100 captions, while the unchanged judge guard defaults to 300 without this argument. This preserves the specified input/count and the original guard. Tier-A captions remain 2048 tokens; both three-pass judges remain separate from Smoke 1's 1024-token/single-pass evaluation. No approval sync, remote checkout, submission, API call or passing result is claimed.

- 2026-10-16: aligned the documented output/checkpoint paths with native attempt a01 and Smoke 1 attempt a02. Replaced the historical ReCap-256 availability assumption with its completed setup fetch; the approved missing-set exception and all scientific criteria remain unchanged.

- 2026-10-15 17:36:27 UTC: recorded actual pre-launch judge submission `2733417ed7e3e2c4` at **17:30:05 UTC**, frozen HEAD `4b3bd2775088da3b52d9a2690f60ba07f8a36655`, unchanged original five-image/one-pass command and 0-GPU / 2-CPU / 8192-MiB / 15-minute shape. The [published gate](setup/evidence/prelaunch-gate.json) SHA256 is `a0ae8755d09bd529c43a08106602701b2119127b8d85ee2f9e28a71cdaaeed5f`; [submission](setup/evidence/smoke6-judge-check-a01/submission.json) SHA256 `21e47dd7ee0c425f3bdf58afaf2ea14e820d833e314c07ca24d316d57235a7f5`; manifest SHA256 `b2b2287b0d60a4136020a6c5c4bda61742d5000f2460d610f449b18351be721e`. The gate binds actual Smoke 1 setup, checkpoint-300 and full100 evidence; the frozen worker validates the subset required by each mode. [Exact receipt-copy inventory](setup/evidence/receipt-copy-20261015T173627Z.json). One [allowlisted native status read](setup/evidence/smoke6-judge-check-a01/platform-20261015T173627Z.json) at **17:36:27 UTC** reports status 8 / running. Set native lifecycle `status: running`, cluster `merlin`, and the actual judge-check job; preserve approval. This is not a passing judge result. Fixed-caption/tier-A jobs, result collection and Smoke 6 acceptance remain pending; no controller or job was executed by this bookkeeping update.
