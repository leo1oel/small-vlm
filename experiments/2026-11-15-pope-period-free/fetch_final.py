"""Fetch only checkpoint-22667 of thesis-controls runs (P+SEP n-twopass-rsep-s42, R-JOINT
n-reader-joint-s42, P-none n-none-twopass-s42), each file verified by sha256 and size against
the committed return record (experiments/2026-11-07-thesis-controls/results/<run>/checkpoints.json),
into <dest root>/<run>/checkpoint-22667. score.sh calls it with a node-local dest root.

  python experiments/2026-11-15-pope-period-free/fetch_final.py \
    devtools experiments/2026-11-07-thesis-controls/results <dest root> <run> [<run> ...]

Needs AZURE_SAS_TOKEN (vlm_load_secrets AZURE_SAS_TOKEN).
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, sys.argv[1])  # repo devtools
from fetch_azure_assets import container_from_env, fetch, sha256_file  # noqa: E402

records = Path(sys.argv[2])
dest_root = Path(sys.argv[3])
container = container_from_env()
for run in sys.argv[4:]:
    record = json.loads((records / run / "checkpoints.json").read_text())
    files = record["checkpoints"]["checkpoint-22667"]["files"]
    dest = dest_root / run / "checkpoint-22667"
    for name, info in sorted(files.items()):
        got = fetch(container, info["blob"], dest / name, info["sha256"])
        actual = sha256_file(dest / name)
        assert actual == info["sha256"], (name, actual)
        assert (dest / name).stat().st_size == info["bytes"], name
        print(f"{run}/{name}: {'downloaded' if got else 'present'} sha256 ok {actual}", flush=True)
print("all verified")
