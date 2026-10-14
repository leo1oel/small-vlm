---
id: 2026-10-14-seed-smoke-judge
title: "[P0-X] Smoke 6: three CAPEval judge passes from the seed cluster on Tillicum's step-300 captions"
# proposed -> approved -> running -> results -> done, or abandoned (docs/experiment-workflow.md)
status: proposed
owner: firstmate (svlm-seed-smoke)
# The agent that launches it once approved. The runner:<name> label on the Linear issue wins over this field; empty means tillicum, the captain's own agent (docs/experiment-workflow.md#runners).
runner: seed
question: Does the CAPEval judge, run three times from the seed cluster's nodes on a fixed caption set, complete every checklist item through the same Azure OpenAI model as Tillicum's judge, and how far do its passes differ from each other and from Tillicum's pass?
pr: https://github.com/leo1oel/small-vlm/pull/45
# Linear issue (e.g. SMA-12) where the captain discusses and approves; `new --from-linear`, `new --create-linear` or `link` fills it.
linear: SMA-52
# Becomes exp/sma-12-YYYY-MM-DD-slug when linked, so Linear's GitHub integration links the PR.
branch: exp/sma-52-2026-10-14-seed-smoke-judge
# Full SHA the jobs run, recorded at approval. Later commits may only touch experiments/.
commit:
config: none (judge only)
launcher: devtools/eval_capeval_judge.slurm, three passes over results/tillicum-default-levers/capeval-captions.json
# The cluster profile the jobs run on (docs/clusters/<name>.md); required once launched.
cluster:
# Absolute path on the runner's cluster, normally $VLM_RUNS_ROOT/<id>.
output_root: $VLM_RUNS_ROOT/2026-10-14-seed-smoke-judge (the runner records the absolute path at launch)
gpu_budget: 0 GPU-hours (the profile's api shape); 3 judge jobs x about 10 min, 3 x 5,169 Azure OpenAI checklist calls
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

# [P0-X] Smoke 6: three CAPEval judge passes from the seed cluster on Tillicum's step-300 captions

Smoke 6 of 6 for runner `seed`; run it after Smoke 1, whose setup it reuses.
Follow [docs/onboarding-external-agent.md](../../docs/onboarding-external-agent.md) for every step; this spec says what runs and what counts as passing.

## Question and hypothesis

Every campaign result is scored by the CAPEval judge, an Azure OpenAI deployment called once per image with that image's checklist, so the seed cluster's judge jobs must reach the endpoint from its nodes, finish every item under rate limits, and use the same model as Tillicum's.
The judge is an API, so the cluster cannot change its scores, but the model is not deterministic, and the campaign's decision rules need to know how much a re-judge of the same captions moves C and P.
This smoke judges one fixed caption set three times from the seed cluster and compares the passes with each other and with Tillicum's pass on the same captions.
Its pass-to-pass spread is a first measurement for SMA-12 (P0.2, which re-judges the fp32 captions three times on Tillicum).

## Design

| Input                                                                                       | Passes                                    |
| ------------------------------------------------------------------------------------------- | ----------------------------------------- |
| [`results/tillicum-default-levers/capeval-captions.json`](results/tillicum-default-levers/) | pass1, pass2, pass3: identical judge jobs |

The captions are the 100 CAPEval captions of Tillicum's step-300 default-levers checkpoint (docs/training-throughput.md, Validation), 5,169 checklist items, judged once on Tillicum on 2026-10-10 by `gpt-5.4-2026-03-05` at C 24.03, P 6.12 (yes 76, no 1,166).
That evaluation directory was brought in with `experiments.py collect`, so the captions, Tillicum's per-item verdicts (`judge/evaluate.jsonl.gz`) and its metrics travel with this spec, recorded with their sha256 in `collected.json`.

## Run

Environment: the cluster profile from Smoke 1 (bring it onto this branch as runbook step 5 says; the approval covers it, see Smoke 1's Run section) and the same venv.
The judge runs on the nodes of the profile's `api` shape; when Smoke 1 found `azure-openai-egress` unreachable there, run it with the shape that reaches the endpoint and say which in the Log.

Before launch (runbook step 10), a five-image judge pass: `CAPTIONS=experiments/$ID/results/tillicum-default-levers/capeval-captions.json MODEL_NAME=$ID-smoke OUTPUT_DIR=$VLM_RUNS_ROOT/$ID-smoke LIMIT=5 devtools/submit.sh api --time=00:15:00 devtools/eval_capeval_judge.slurm`.

After approval, from the launch checkout (runbook step 11), three passes at once:

```bash
ID=2026-10-14-seed-smoke-judge; ROOT=$VLM_RUNS_ROOT/$ID; export VLM_LOG_DIR=$ROOT/logs
for pass in pass1 pass2 pass3; do
  JOB=$(CAPTIONS=$PWD/experiments/$ID/results/tillicum-default-levers/capeval-captions.json MODEL_NAME=$ID-$pass \
    OUTPUT_DIR=$ROOT/$pass devtools/submit.sh api --parsable --time=00:45:00 devtools/eval_capeval_judge.slurm)
  echo "  - {id: $JOB, arm: $pass, kind: judge}"
done
```

Once all three completed, from the experiment checkout:

```bash
for pass in pass1 pass2 pass3; do uv run --no-sync python devtools/experiments.py collect $ID $pass $ROOT/$pass; done
uv run --no-sync python - experiments/$ID/results/tillicum-default-levers/judge $ROOT/pass1 $ROOT/pass2 $ROOT/pass3 <<'EOF' \
  | tee experiments/$ID/results/agreement.json
import gzip, itertools, json, sys
ref, passes = sys.argv[1], sys.argv[2:]
def load(d):
    path = f"{d}/evaluate.jsonl"
    try:
        lines = open(path).read().splitlines()
    except FileNotFoundError:
        lines = gzip.open(path + ".gz", "rt").read().splitlines()
    rows = [json.loads(line) for line in lines]
    verdicts = {(r["image_id"], v["item_index"]): v["verdict"] for r in rows for v in r.get("gt_verdicts") or []}
    summary = next(iter(json.load(open(f"{d}/metrics.json"))["models"].values()))["summary"]
    model = json.load(open(f"{d}/judge_metadata.json")).get("response_models")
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

## Expected outputs

- `$ROOT/pass{1,2,3}/` judge outputs, collected into `results/pass{1,2,3}/`; logs under `$ROOT/logs/`.
- `results/agreement.json`: images, failed images, items, C, P and the response model of each pass and of Tillicum's, and the share of checklist items with the same verdict for every pair.

## Evaluation plan

The smoke passes when each of the three jobs completed with 100 images, no failed image (`status` ok everywhere) and 5,169 judged items, and every pass's `judge_metadata.json` names the same response model as Tillicum's (`gpt-5.4-2026-03-05`).
The numbers it reports are measurements, not pass criteria: the spread of C and P across the three passes, each pass minus Tillicum's (C 24.03, P 6.12), and the per-item verdict agreement.
A model other than Tillicum's fails the smoke, since it makes every seed CAPEval number incomparable; a pass-to-pass C spread above 3 points is flagged on the PR, because the campaign's decision rules treat about 3 C as one judge-noise margin.

## Results

Filled at the results stage: pass or fail, the table of C and P per pass beside Tillicum's, the verdict agreement, the wall time per pass and any retries or rate-limit errors in the logs.

## Log

- 2026-10-14: proposed by firstmate (svlm-seed-smoke) as Smoke 6 of the seed onboarding series; Tillicum's evaluation of the step-300 default-levers checkpoint collected into `results/tillicum-default-levers/`, and the agreement snippet checked on it (agreement 1.0 against itself).
