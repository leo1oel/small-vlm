#!/usr/bin/env bash
#SBATCH --partition=gpu-h200-mig
#SBATCH --account=video
#SBATCH --qos=normal
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=1
#SBATCH --mem=24G
#SBATCH --time=24:00:00
#SBATCH --output=/gpfs/scrubbed/jiawei/vision-distill-stage1/cc12m-ce-20260916/logs/prepare-%j.log
set -euo pipefail
REPO=${REPO:-/gpfs/projects/krishna/jiaweigu/small-vlm}
ROOT=/gpfs/scrubbed/jiawei/vision-distill-stage1/cc12m-ce-20260916
export PYTHONPATH="$REPO/src"
cd "$REPO"
MODE=${1:-full}
case "$MODE" in
  full) DATASET=dataset ;;
  smoke) DATASET=smoke-dataset ;;
  *) exit 2 ;;
esac
.venv/bin/python - "$ROOT" "$DATASET" <<'PY'
import json
import sys
from pathlib import Path
from vlm.data.vision_distill_mixture import cc12m_dataset_provenance, cc12m_shards
source = Path('/gpfs/scrubbed/jiawei/datasets/cc12m-wds')
root = Path(sys.argv[1])
target = root / sys.argv[2]
target.mkdir(parents=True, exist_ok=True)
shards = cc12m_shards(source)
if sys.argv[2] == 'smoke-dataset':
    shards = shards[:16]
for shard in shards:
    link = target / shard.name
    if link.is_symlink():
        assert link.resolve() == shard.resolve()
    else:
        assert not link.exists()
        link.symlink_to(shard)
provenance = cc12m_dataset_provenance(source)
provenance['sample_unit'] = 'image-caption pair; original UTF-8 txt target'
provenance['indexed_shards'] = len(shards)
(root / f'{sys.argv[2]}-provenance.json').write_text(json.dumps(provenance, indent=2))
PY
# Only private index sidecars are written; original tar targets are read-only.
# Never use --fix-duplicates, which would rewrite source shards.
.venv/bin/energon prepare "$ROOT/$DATASET" --non-interactive \
  --sample-type CrudeWebdataset --split-ratio 1,0,0 --num-workers 1 --no-progress
.venv/bin/python - "$ROOT" "$DATASET" <<'PY'
import json
import sys
from pathlib import Path
root = Path(sys.argv[1])
counts = json.loads((root / sys.argv[2] / '.nv-meta/.info.json').read_text())['shard_counts']
source = json.loads(Path('/gpfs/scrubbed/jiawei/datasets/cc12m-wds/_info.json').read_text())['splits']['train']
expected = dict(zip(source['filenames'], source['shard_lengths'], strict=True))
if sys.argv[2] == 'smoke-dataset':
    expected = dict(list(expected.items())[:16])
assert counts == expected, 'Indexed shard counts differ from published CC12M counts'
print('CC12M_INDEX_VERIFIED', len(counts), sum(counts.values()), flush=True)
PY
