#!/usr/bin/env bash
#SBATCH --job-name=tier-a-bench
#SBATCH --gpus=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=30G
#SBATCH --time=01:00:00
# Wall time and GPU utilization of each tier-A phase (devtools/eval_tier_a.slurm) for
# one or more checkpoints, run with the eval_tier_a.slurm of a code tree, so the same
# launcher times the code before and after a change:
#
#   CODE=<code tree> LIMIT=<n> devtools/submit.sh eval [sbatch options] \
#     devtools/benchmark_eval_tier_a.slurm <output root> <part,...> <name>=<checkpoint>...
#
# CODE defaults to this checkout (a `git archive` export of another commit times that
# commit); <part> is an eval_tier_a.slurm part (scores, captions, milestone, centroid);
# LIMIT and CAPTION_LIMIT (default LIMIT) smoke the measurements on n items. Each
# checkpoint's outputs go to <output root>/<name>, and <output root>/phases.tsv gets one
# row per phase: name, part, phase, seconds, mean and median GPU utilization (nvidia-smi:
# the share of time any kernel runs) and mean SM activity (DCGM field 1002: the share of
# SM time with work, which platforms that kill idle jobs watch), each sampled every second
# and "NA" where unavailable (a MIG slice, or a node without dcgmi).
set -euo pipefail
ROOT=${1:?output root}
PARTS=${2:?parts}
shift 2
REPO=${REPO:-${SLURM_SUBMIT_DIR:-$PWD}}
CODE=${CODE:-$REPO}
mkdir -p "$ROOT"
nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used --format=csv,noheader,nounits \
  -l 1 > "$ROOT/gpu-$SLURM_JOB_ID.csv" &
SAMPLER=$!
DCGM=""
if command -v dcgmi > /dev/null; then
  # DCGM numbers every GPU of the node; find this job's by its UUID.
  uuid=$(nvidia-smi --query-gpu=uuid --format=csv,noheader | head -1) || true
  gpu_id=$(dcgmi discovery -l 2>/dev/null \
    | awk -v uuid="$uuid" '$2 ~ /^[0-9]+$/ {id = $2} uuid != "" && index($0, uuid) {print id; exit}') || true
  { [[ -n "$gpu_id" ]] && dcgmi dmon -e 1002 -d 1000 -i "$gpu_id" 2>&1 | while IFS= read -r line; do
      echo "$(date +%s) $line"
    done; } > "$ROOT/dcgm-$SLURM_JOB_ID.txt" &
  DCGM=$!
fi
trap 'kill $SAMPLER $DCGM 2>/dev/null || true' EXIT
for pair in "$@"; do
  NAME=${pair%%=*}
  CHECKPOINT=${pair#*=}
  mkdir -p "$ROOT/$NAME"
  for part in ${PARTS//,/ }; do
    limit=${LIMIT:-}
    [[ "$part" != captions ]] || limit=${CAPTION_LIMIT:-$limit}
    LIMIT=$limit REPO=$CODE bash "$CODE/devtools/eval_tier_a.slurm" "$CHECKPOINT" "$ROOT/$NAME" \
      "$part" 2>&1 | tee "$ROOT/$NAME/$part-$SLURM_JOB_ID.log"
  done
done
kill $SAMPLER $DCGM 2>/dev/null || true
python3 - "$ROOT" "$SLURM_JOB_ID" "$@" <<'EOF'
import csv, datetime, re, statistics, sys
from pathlib import Path

root, job, pairs = Path(sys.argv[1]), sys.argv[2], sys.argv[3:]
samples = []
for row in csv.reader((root / f"gpu-{job}.csv").open()):
    stamp = datetime.datetime.strptime(row[0].strip(), "%Y/%m/%d %H:%M:%S.%f").astimezone()
    util = row[1].strip()
    samples.append((stamp, float(util) if util.replace(".", "").isdigit() else None))
sm = []
dcgm = root / f"dcgm-{job}.txt"
for line in dcgm.read_text().splitlines() if dcgm.exists() else []:
    fields = line.split()
    if len(fields) == 4 and fields[1] == "GPU" and fields[3].replace(".", "").isdigit():
        stamp = datetime.datetime.fromtimestamp(int(fields[0])).astimezone()
        sm.append((stamp, float(fields[3])))
with (root / "phases.tsv").open("a") as sink:
    for pair in pairs:
        name = pair.split("=", 1)[0]
        for log in sorted((root / name).glob(f"*-{job}.log")):
            starts = {}
            for line in log.read_text().splitlines():
                if m := re.match(r"\[tier-a\] (\S+) start (\S+)", line):
                    starts[m[1]] = datetime.datetime.fromisoformat(m[2])
                elif m := re.match(r"\[tier-a\] (\S+) done in (\d+) s", line):
                    begin = starts[m[1]]
                    end = begin + datetime.timedelta(seconds=int(m[2]))
                    util = [u for t, u in samples if begin <= t <= end and u is not None]
                    mean = f"{statistics.fmean(util):.1f}" if util else "NA"
                    median = f"{statistics.median(util):.1f}" if util else "NA"
                    active = [a for t, a in sm if begin <= t <= end]
                    sm_mean = f"{statistics.fmean(active):.3f}" if active else "NA"
                    part = log.name.rsplit("-", 1)[0]
                    sink.write(f"{name}\t{part}\t{m[1]}\t{m[2]}\t{mean}\t{median}\t{sm_mean}\n")
EOF
cat "$ROOT/phases.tsv"
